# SPDX-License-Identifier: Apache-2.0
"""Startup policy and isolation for the M4 Max distribution."""

import hashlib
import subprocess
import sys
from unittest.mock import Mock

import pytest

from m4max import models, serve
from omlx import cli
from omlx.patches import qwen4_speculation


@pytest.mark.parametrize(
    ("report", "choice"),
    [
        ("Currently in use:\n powermode   1\n", "mtp"),
        ("powermode 2", "dflash2"),
        ("powermode 0", "mtp"),
        ("lowpowermode 1", "mtp"),
        ("powermode 1\npowermode 2", "mtp"),
        ("powermode 20", "mtp"),
    ],
)
def test_power_selects_one_head(report, choice, monkeypatch):
    read = Mock(return_value=report)
    monkeypatch.setattr(subprocess, "check_output", read)
    assert serve.select_head("performance", "auto")[0] == choice
    read.assert_called_once_with(["/usr/bin/pmset", "-g"], text=True, timeout=5)


def test_no_power_information_uses_checkpoint_head(monkeypatch):
    monkeypatch.setattr(subprocess, "check_output", Mock(side_effect=OSError))
    assert serve.select_head("performance", "auto") == ("mtp", "pmset unavailable")


def test_manual_and_memory_selection_do_not_depend_on_pmset(monkeypatch):
    monkeypatch.setattr(subprocess, "check_output", Mock(side_effect=AssertionError))
    for head in ("mtp", "dflash2"):
        assert serve.select_head("performance", head)[0] == head
    assert serve.select_head("memory", "auto")[0] == "mtp"
    with pytest.raises(ValueError, match="native MTP"):
        serve.select_head("memory", "dflash2")


def test_memory_profile_keeps_the_native_expert_offload_path(tmp_path):
    server, config = serve.settings(tmp_path, True, None)
    model = config["models"][serve.MODEL]
    assert server["cache"]["hot_cache_max_size"] == "256MB"
    assert server["cache"]["ssd_cache_max_size"] == "3GB"
    assert not server["cache"]["hot_cache_write_through"]
    assert model["mtp_enabled"] and model["mtp_adaptive_max_depth"] == 4
    assert model["moe_expert_offload_enabled"]
    assert model["moe_expert_offload_resident_fraction"] == 0.03125
    assert model["qwen4_ple_ssd_offload"] and not model["qwen35_ane_prefill_enabled"]


def test_external_head_only_quantizes_the_draft(tmp_path):
    draft = tmp_path / "draft"
    server, config = serve.settings(tmp_path, False, draft)
    model = config["models"][serve.MODEL]
    assert server["server"] == {"host": "127.0.0.1", "cors_origins": []}
    assert server["cache"]["hot_cache_only"]
    assert server["cache"]["hot_cache_max_size"] == "3GB"
    assert model["dflash_enabled"] and not model["mtp_enabled"]
    assert model["dflash_draft_model"] == str(draft)
    assert model["dflash_draft_quant_enabled"]
    assert model["dflash_draft_quant_weight_bits"] == 4
    assert model["dflash_draft_quant_group_size"] == 64
    assert model["qwen4_ple_ssd_offload"] and model["qwen35_ane_prefill_enabled"]


def test_check_rejects_changed_model_code_and_truncated_shards(tmp_path):
    code = tmp_path / "processor.py"
    code.write_bytes(b"pinned")
    shard = tmp_path / "model.safetensors"
    shard.write_bytes(b"data")
    spec = {
        "files": {code.name: hashlib.sha256(code.read_bytes()).hexdigest()},
        "shards": {
            shard.name: {"bytes": 4, "sha256": hashlib.sha256(b"data").hexdigest()}
        },
    }
    serve.verify_checkpoint(tmp_path, spec, True)
    shard.write_bytes(b"test")
    with pytest.raises(ValueError, match="model.safetensors"):
        serve.verify_checkpoint(tmp_path, spec, True)
    shard.write_bytes(b"")
    with pytest.raises(ValueError, match="shard size"):
        serve.verify_checkpoint(tmp_path, spec, False)
    code.write_bytes(b"changed")
    with pytest.raises(ValueError, match="processor.py"):
        serve.verify_checkpoint(tmp_path, spec, False)


def test_service_discovers_only_the_selected_checkpoint(tmp_path, monkeypatch):
    target = tmp_path / "snapshot"
    target.mkdir()
    state = tmp_path / "state"
    state.mkdir()
    monkeypatch.setattr(sys, "argv", [])
    monkeypatch.setattr(serve.os, "environ", serve.os.environ.copy())
    monkeypatch.setattr(qwen4_speculation, "source", "")

    def start(*, drain_on_exit):
        assert drain_on_exit is True
        assert "--no-hf-cache" in sys.argv
        assert sys.argv[sys.argv.index("--host") + 1] == "127.0.0.1"
        assert sys.argv[sys.argv.index("--model-dir") + 1] == str(state / "models")
        assert (state / "models" / serve.MODEL).resolve() == target
        assert qwen4_speculation.source == "mtp"

    monkeypatch.setattr(cli, "main", start)
    serve._serve(state, target, None, "mtp", False, 8000, drain_on_exit=True)


def test_model_library_downloads_only_missing_pinned_files(tmp_path, monkeypatch):

    folder, draft = models.folders(tmp_path)
    assert draft == tmp_path / serve.DRAFT
    assert folder == tmp_path / serve.MODEL
    with pytest.raises(ValueError, match="上级目录"):
        models.folders(folder)
    shard = b"weights"
    spec = {
        "model": "example/test",
        "revision": "fixed",
        "files": {"model.safetensors": hashlib.sha256(shard).hexdigest()},
    }

    def download(repo, filename, *, revision, local_dir, endpoint, token):
        assert (repo, revision, endpoint, token) == (
            "example/test",
            "fixed",
            "https://huggingface.co",
            False,
        )
        local_dir.mkdir()
        dest = local_dir / filename
        dest.write_bytes(shard)
        return dest

    fetch = Mock(side_effect=download)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", fetch)
    models.install(folder, spec)
    models.install(folder, spec)
    assert fetch.call_count == 1
    path = folder / "model.safetensors"
    path.write_bytes(b"other")
    with pytest.raises(ValueError, match="SHA-256"):
        models.install(folder, spec)
    assert path.read_bytes() == b"other"


@pytest.mark.parametrize(
    ("mode", "preferred", "native", "external", "expected"),
    [
        ("performance", "mtp", False, True, "dflash2"),
        ("performance", "dflash2", True, False, "mtp"),
        ("performance", "dflash2", False, False, "none"),
        ("memory", "mtp", False, True, "none"),
        ("memory", "mtp", True, True, "mtp"),
    ],
)
def test_available_head(mode, preferred, native, external, expected):
    assert serve.available_head(mode, preferred, native, external) == expected


def test_no_draft_keeps_backbone_and_ple(tmp_path):
    _, config = serve.settings(tmp_path, False, None, native=False)
    options = config["models"][serve.MODEL]
    assert not options["mtp_enabled"] and not options["dflash_enabled"]
    assert options["qwen4_ple_ssd_offload"]


def test_missing_external_draft_does_not_block_start(tmp_path, monkeypatch):
    target, draft = models.folders(tmp_path)
    target.mkdir()
    monkeypatch.setattr(models, "verify_target", lambda path: True)
    assert models.inventory(tmp_path) == {
        "target": str(target), "draft": str(draft), "native": True, "external": False
    }
