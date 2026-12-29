# SPDX-License-Identifier: Apache-2.0
"""Start a single Qwen4 service on M4 Max with an isolated oMLX configuration."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors import safe_open

HERE = Path(__file__).resolve().parent
LOCAL = HERE.parent / ".m4max"
CHECKPOINTS = json.loads((HERE / "checkpoints.json").read_text())
MODEL = CHECKPOINTS["target"]["model"].split("/")[-1]
DRAFT = CHECKPOINTS["draft"]["model"].split("/")[-1]


def select_head(mode, head):
    """Choose once at startup, without changing the system power policy."""
    if mode == "memory":
        if head == "dflash2":
            raise ValueError("Memory mode requires the native MTP head")
        return "mtp", "memory mode"
    if head != "auto":
        return head, "manual"
    try:
        report = subprocess.check_output(["/usr/bin/pmset", "-g"], text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return "mtp", "pmset unavailable"
    modes = re.findall(r"^\s*powermode\s+(\S+)\s*$", report, re.MULTILINE)
    if modes == ["2"]:
        return "dflash2", "high power"
    if modes == ["1"] or (
        not modes and re.search(r"(?m)^\s*lowpowermode\s+1\s*$", report)
    ):
        return "mtp", "low power"
    return "mtp", "automatic" if modes == ["0"] else "unknown power mode"


def _verify_file(path, digest):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch: {path}")


def verify_checkpoint(folder, spec, full):
    """Check executable model code before enabling trust_remote_code."""
    if not folder.is_dir():
        raise ValueError(f"Missing {spec['model']} at {folder}")
    for name, digest in spec["files"].items():
        _verify_file(folder / name, digest)
    shards = spec.get("shards", {})
    for name, record in shards.items():
        path = folder / name
        if path.stat().st_size != record["bytes"]:
            raise ValueError(f"Unexpected shard size: {path}")
        if full:
            _verify_file(path, record["sha256"])
    for path in folder.iterdir():
        if path.name in spec["files"] or path.name in shards:
            continue
        if path.suffix in {".py", ".safetensors", ".pt", ".bin"} or path.name.endswith(
            ".index.json"
        ):
            raise ValueError(f"Unexpected checkpoint file: {path}")


def verify_target(folder, full=False):
    """Return native head availability only after validating the backbone."""
    spec = CHECKPOINTS["target"]
    index = "model.safetensors.index.json"
    if full or not (folder / index).is_file():
        verify_checkpoint(folder, spec, full)
        return True
    raw = (folder / index).read_bytes()
    if hashlib.sha256(raw).hexdigest() == spec["files"][index]:
        verify_checkpoint(folder, spec, False)
        return True

    # Only the native tensors may be omitted from the pinned layout.
    weights = json.loads(raw)["weight_map"]
    if any(key.startswith("mtp.") for key in weights):
        raise ValueError("Unexpected MTP checkpoint index")
    for name, digest in spec["files"].items():
        if name != index:
            _verify_file(folder / name, digest)
    if set(weights.values()) != set(spec["shards"]):
        raise ValueError("Unexpected backbone shards")
    for path in folder.iterdir():
        if (
            path.name not in spec["files"]
            and path.name not in spec["shards"]
            and (
                path.suffix in {".py", ".safetensors", ".pt", ".bin"}
                or path.name.endswith(".index.json")
            )
        ):
            raise ValueError(f"Unexpected checkpoint file: {path}")
    layout = {}
    for name in spec["shards"]:
        with safe_open(folder / name, framework="numpy") as shard:
            for key in shard.keys():
                if key.startswith("mtp."):
                    continue
                if weights.get(key) != name:
                    raise ValueError("Invalid backbone index")
                tensor = shard.get_slice(key)
                layout[key] = [name, tensor.get_dtype(), tensor.get_shape()]
    digest = hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()
    if len(weights) != len(layout) or digest != spec["backbone_layout"]:
        raise ValueError("Incomplete backbone")
    return False


def available_head(mode, preferred, native, external):
    """Keep the memory budget even when only the external head exists."""
    if external and mode == "performance" and (preferred == "dflash2" or not native):
        return "dflash2"
    return "mtp" if native else "none"


def settings(models, memory, draft, *, native=True):
    """Build the server and model presets without writing to the user's oMLX home."""
    cache = {
        "ane_compile_cache": True,
        "enabled": True,
        "gdn_ssd_split_enabled": False,
        "hot_cache_max_size": "256MB" if memory else "3GB",
        "hot_cache_only": not memory,
    }
    if memory:
        cache.update(hot_cache_write_through=False, ssd_cache_max_size="3GB")
    server = {
        "version": "1.0",
        "cache": cache,
        "memory": {"prefill_memory_guard": False},
        "model": {
            "model_dir": str(models),
            "model_dirs": [str(models)],
            "model_fallback": False,
            "hide_helper_models": False,
        },
        "scheduler": {"chunked_prefill": False, "max_concurrent_requests": 1},
        "server": {"host": "127.0.0.1", "cors_origins": []},
    }
    options = {
        "a8_prefill_enabled": False,
        "dflash_enabled": draft is not None,
        "moe_expert_offload_enabled": memory,
        "mtp_adaptive_max_depth": 4 if memory else 7,
        "mtp_enabled": native and draft is None,
        "qwen35_ane_prefill_dual_ane": False,
        "qwen35_ane_prefill_enabled": not memory,
        "qwen35_ane_prefill_fused_down": True,
        "qwen35_ane_prefill_gdn": True,
        "qwen35_ane_prefill_gdn_fraction": 2 / 3,
        "qwen35_ane_prefill_gdn_max_layers": 18,
        "qwen35_ane_prefill_max_layers": 24,
        "qwen35_ane_prefill_sequence_length": 2048,
        "qwen35_ane_prefill_shared_fraction": 1.0,
        "qwen35_ane_prefill_tail_padding_min_tokens": 512,
        "qwen4_ple_ssd_offload": True,
        "specprefill_enabled": False,
        "trust_remote_code": True,
        "turboquant_kv_bits": 8.0,
        "turboquant_kv_enabled": True,
        "turboquant_kv_scheme": "affine8",
        "vlm_mtp_enabled": False,
    }
    if memory:
        options["moe_expert_offload_resident_fraction"] = 8 / 256
    if draft is not None:
        options.update(
            dflash_draft_model=str(draft),
            dflash_draft_quant_enabled=True,
            dflash_draft_quant_weight_bits=4,
            dflash_draft_quant_group_size=64,
            dflash_block_size=8,
            dflash_verify_mode="adaptive",
        )
    return server, {"version": 3, "models": {MODEL: options}}


def _serve(state, target, draft, head, memory, port, *, drain_on_exit=False):
    models = state / "models"
    models.mkdir()
    (models / MODEL).symlink_to(target, target_is_directory=True)
    server, model = settings(models, memory, draft, native=head == "mtp")
    (state / "settings.json").write_text(json.dumps(server))
    (state / "model_settings.json").write_text(json.dumps(model))
    os.environ.update(
        TMPDIR=str(state), HF_MODULES_CACHE=str(state / "modules"), HF_HUB_OFFLINE="1"
    )
    for key in (
        "OMLX_CACHE_ENABLED",
        "OMLX_SSD_CACHE_DIR",
        "OMLX_SSD_CACHE_MAX_SIZE",
        "OMLX_HOT_CACHE_ONLY",
        "OMLX_HOT_CACHE_WRITE_THROUGH",
        "OMLX_GDN_SSD_SPLIT_ENABLED",
        "OMLX_GDN_SNAPSHOT_STORAGE",
        "OMLX_QWEN4_ANE_Z",
        "OMLX_QWEN4_ANE_SHARED",
        "OMLX_LOCAL_BENCH_QWEN4_STEP",
        "MLX_MAX_MB_PER_BUFFER",
        "MLX_MAX_OPS_PER_BUFFER",
        "MLX_METAL_FAST_SYNCH",
    ):
        os.environ.pop(key, None)

    from omlx.cli import main as serve
    from omlx.patches import qwen4_speculation
    from omlx.scheduler import session_prefix_cache

    if not memory and head != "none":
        qwen4_speculation.configure(head)
    sys.argv = [
        "omlx",
        "serve",
        "--headless",
        "--no-hf-cache",
        "--base-path",
        str(state),
        "--model-dir",
        str(models),
        "--host",
        server["server"]["host"],
        "--port",
        str(port),
        "--memory-guard",
        "off",
        "--max-concurrent-requests",
        str(server["scheduler"]["max_concurrent_requests"]),
    ]
    print(f"http://127.0.0.1:{port}/v1  ·  Ctrl+C to stop", flush=True)
    with session_prefix_cache(state / "cache") if memory else nullcontext():
        return serve(drain_on_exit=drain_on_exit)


def main(argv=None):
    """Run the M4 Max preset or validate a local installation without loading weights."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--mode", choices=("performance", "memory"), default="performance"
    )
    parser.add_argument("--head", choices=("auto", "mtp", "dflash2"), default="auto")
    parser.add_argument("--model", type=Path, default=LOCAL / MODEL)
    parser.add_argument("--draft", type=Path, default=LOCAL / DRAFT)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--check", action="store_true", help="Check files without serving"
    )
    parser.add_argument(
        "--verify-weights", action="store_true", help="Hash all target shards"
    )
    parser.add_argument(
        "--drain-on-exit",
        action="store_true",
        help="Let in-flight requests finish on shutdown",
    )
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535")
    try:
        head, reason = select_head(args.mode, args.head)
        target = args.model.expanduser().resolve()
        native = verify_target(target, args.verify_weights)
        draft = None
        if head == "dflash2" or (
            not native and args.mode == "performance" and args.head == "auto"
        ):
            candidate = args.draft.expanduser().resolve()
            try:
                verify_checkpoint(candidate, CHECKPOINTS["draft"], True)
                draft = candidate
            except (OSError, ValueError):
                if args.head != "auto":
                    raise
        if not native and args.head == "mtp":
            raise ValueError("Missing native MTP")
        head = available_head(args.mode, head, native, draft is not None)
        print(f"{MODEL} · {args.mode} · {head} ({reason}) · PLE SSD", flush=True)
    except (OSError, ValueError) as exc:
        parser.error(f"{exc}. Check --model and --draft or select --head mtp.")
    if args.check:
        return
    LOCAL.mkdir(mode=0o700, exist_ok=True)
    with (LOCAL / "service.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another M4 Max service is running. Stop it before switching.")
        with TemporaryDirectory(prefix="session-", dir=LOCAL) as folder:
            return _serve(
                Path(folder),
                target,
                draft,
                head,
                args.mode == "memory",
                args.port,
                drain_on_exit=args.drain_on_exit,
            )


if __name__ == "__main__":
    raise SystemExit(main())
