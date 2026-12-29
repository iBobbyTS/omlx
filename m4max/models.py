# SPDX-License-Identifier: Apache-2.0
"""Check or complete a local Qwen4 installation for the menu app."""

import argparse
import json
from pathlib import Path

from .serve import CHECKPOINTS, DRAFT, MODEL, _verify_file, verify_checkpoint


def folders(root):
    """Resolve both model repositories within one local library."""
    if not root.is_absolute():
        raise ValueError("请填写绝对路径或选择目录")
    if root.name in (MODEL, DRAFT) or (root / "model.safetensors.index.json").is_file():
        raise ValueError("请选择包含两个模型子目录的上级目录")
    if root.exists() and not root.is_dir():
        raise ValueError("请选择文件夹")
    return root / MODEL, root / DRAFT


def install(folder, spec):
    """Download only missing files from the pinned Hugging Face revision."""
    from huggingface_hub import hf_hub_download

    files = dict(spec["files"])
    files.update(
        {name: record["sha256"] for name, record in spec.get("shards", {}).items()}
    )
    folder.mkdir(parents=True, exist_ok=True)
    for name, digest in files.items():
        path = folder / name
        if path.exists():
            if name in spec.get("shards", {}):
                if path.stat().st_size != spec["shards"][name]["bytes"]:
                    raise ValueError(f"已有分片大小异常，请先移走 {path}")
            else:
                _verify_file(path, digest)
            continue
        print(json.dumps({"progress": f"{folder.name} / {name}"}), flush=True)
        staging = folder / ".qwen4-download"
        if staging.is_symlink() or path.is_symlink():
            raise ValueError(f"无法写入符号链接 {path}")
        source = Path(
            hf_hub_download(
                spec["model"],
                name,
                revision=spec["revision"],
                local_dir=staging,
                endpoint="https://huggingface.co",
                token=False,
            )
        )
        _verify_file(source, digest)
        if path.exists():
            raise FileExistsError(path)
        source.rename(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    try:
        target, draft = folders(args.directory.expanduser())
        for key, folder in (("target", target), ("draft", draft)):
            spec = CHECKPOINTS[key]
            if args.download:
                install(folder, spec)
            if not folder.is_dir():
                raise FileNotFoundError(folder)
            verify_checkpoint(folder, spec, False)
            if key == "target":
                index = json.loads(
                    (folder / "model.safetensors.index.json").read_text()
                )
                if not any(k.startswith("mtp.") for k in index["weight_map"]):
                    raise ValueError("主干缺少原生 MTP 权重")
        print(json.dumps({"target": str(target), "draft": str(draft)}))
    except FileNotFoundError as error:
        detail = str(error) if args.download else "模型文件不完整，点击下载补齐"
        print(json.dumps({"error": detail}))
        return 1
    except (OSError, ValueError, RuntimeError) as error:
        print(json.dumps({"error": str(error)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
