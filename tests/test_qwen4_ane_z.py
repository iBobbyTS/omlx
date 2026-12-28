# SPDX-License-Identifier: Apache-2.0
import threading
from types import SimpleNamespace

import mlx.core as mx
import pytest

from omlx.patches import qwen4_ane_prefill, qwen4_ane_z


@pytest.mark.parametrize("overlap", [False, True])
def test_ane_z_uses_stock_projection_for_a_tail_and_skips_gpu_z_for_a_tile(
    monkeypatch, overlap
):
    calls = []
    program = object()
    state = qwen4_ane_z.ZProjection(program, 32, 0, overlap)
    module = SimpleNamespace(
        _omlx_ane_gdn_state=state,
        in_proj_z=lambda inputs: calls.append("gpu-z") or inputs,
    )

    def planar(packed, active_model):
        assert active_model is program
        assert packed.dtype == mx.float16
        assert packed.shape == (8, 32)
        calls.append("ane-z")
        return packed + 2

    monkeypatch.setattr(qwen4_ane_z.ane, "_ext", SimpleNamespace(ane_planar=planar))
    monkeypatch.setattr(mx, "async_eval", lambda *unused: calls.append("gpu-qkv"))
    with mx.stream(mx.cpu):
        tile = mx.ones((1, 32, 8), dtype=mx.bfloat16)
        tail = tile[:, :1]
        assert qwen4_ane_z.project_qwen4_ane_z(module, tail, None, None, None) is tail
        output = qwen4_ane_z.project_qwen4_ane_z(module, tile, None, None, None)
        assert output.dtype == tile.dtype
        assert output.shape == tile.shape
        assert mx.all(output == 3).item()
    assert state.calls == 1
    assert calls == ["gpu-z", *(["gpu-qkv"] if overlap else []), "ane-z"]


@pytest.mark.parametrize("program_error", [False, True])
def test_ane_z_only_falls_back_for_a_latched_program_error(monkeypatch, program_error):
    program = SimpleNamespace(has_error=lambda: program_error)
    state = qwen4_ane_z.ZProjection(program, 32, 0, False)
    module = SimpleNamespace(_omlx_ane_gdn_state=state, in_proj_z=lambda inputs: inputs)

    def fail(*unused):
        raise RuntimeError("test dispatch error")

    monkeypatch.setattr(qwen4_ane_z.ane, "_ext", SimpleNamespace(ane_planar=fail))
    with mx.stream(mx.cpu):
        tile = mx.ones((1, 32, 8))
        if program_error:
            assert qwen4_ane_z.project_qwen4_ane_z(module, tile, None, None, None) is tile
            assert module._omlx_ane_gdn_state is None
        else:
            with pytest.raises(RuntimeError, match="test dispatch error"):
                qwen4_ane_z.project_qwen4_ane_z(module, tile, None, None, None)
            assert module._omlx_ane_gdn_state is state
    assert state.calls == 0


def test_ane_pipeline_pads_only_the_offloaded_rows_and_preserves_qk(monkeypatch):
    def project(x, program, independent, category):
        assert category == 1
        assert x.shape == (96, 64)
        assert mx.all(x[65:] == 0).item()
        assert [value.shape for value in independent] == [(1, 65, 128), (1,), (1,)]
        return mx.concatenate([x + 2, x + 3], axis=-1)

    monkeypatch.setattr(
        qwen4_ane_prefill.ane, "_ext", SimpleNamespace(ane_parallel=project)
    )
    program = SimpleNamespace(sequence_length=96)
    calls = []
    bank = SimpleNamespace(tile=96, kind="vz", program=lambda index: calls.append(index) or program)
    procedure = qwen4_ane_prefill._Procedure(bank, 2, 16384)
    state = qwen4_ane_prefill.Projections(procedure, 64)
    with mx.stream(mx.cpu):
        weight, scales, biases = mx.quantize(
            mx.eye(192, 64).astype(mx.bfloat16), group_size=64, bits=8
        )
        qkv = SimpleNamespace(
            weight=weight, scales=scales, biases=biases, group_size=64, bits=8
        )
        module = SimpleNamespace(
            key_dim=64, in_proj_qkv=qkv,
            _project_gates=lambda x: (mx.array([3]), mx.array([5])),
        )
        x = mx.ones((1, 65, 64), dtype=mx.bfloat16)
        assert state.matches(x)
        assert not state.matches(x[:, :63])
        assert calls == []
        mixed, z, b, a = state.gdn_inputs(module, x)
        assert calls == [2]
        assert mixed.shape == (1, 65, 192)
        full = mx.quantized_matmul(
            x, weight, scales, biases, transpose=True, group_size=64, bits=8
        )
        assert mx.array_equal(mixed[..., :128], full[..., :128]).item()
        assert mx.all(mixed[..., 128:] == 3).item()
        assert z.shape == x.shape and mx.all(z == 4).item()
        assert (b.item(), a.item()) == (3, 5)


def test_fp16_bank_builds_once_and_reports_loaded_procedures(monkeypatch):
    class Owner:
        _omlx_ane_resident_program_count = 0
        _omlx_qwen4_ane_layout = {"loaded": [0, 0, 0, 0]}

    class Block:
        def __init__(self, value):
            self.shared_expert = value

    built = []

    class Bank:
        def __init__(self, tile):
            assert tile == 2048
            self.values = []

        def add(self, gate, up, down):
            self.values.append((gate, up, down))

        def compile(self, instance, start, stop):
            built.append((instance, start, stop))
            return self.values

    monkeypatch.setattr(
        qwen4_ane_prefill.ane, "_ext", SimpleNamespace(AneFusedBankBuilder=Bank)
    )
    monkeypatch.setattr(qwen4_ane_prefill, "_dequantize_shared", lambda x: [x] * 3)
    owner = Owner()
    blocks = [Block(2), Block(5)]
    bank = qwen4_ane_prefill._Bank(blocks, "shared", 2048, owner)
    assert built == []
    assert bank.program(1) == (5, 5, 5)
    assert bank.program(0) == (2, 2, 2)
    assert built == [(0, 0, 2)]
    assert owner._omlx_ane_resident_program_count == 1
    assert owner._omlx_qwen4_ane_layout["loaded"] == [2, 0, 0, 0]


def test_prefill_compiles_private_weights_off_the_mlx_owner(monkeypatch):
    owner = threading.get_ident()
    built, seen = [], []

    class Backend:
        _omlx_ane_resident_program_count = 0
        _omlx_qwen4_ane_layout = {"loaded": [0, 0, 0, 0]}

    model = Backend()
    banks = [
        qwen4_ane_prefill._Bank([model], kind, 2048, model)
        for kind in ("vz", "out", "shared")
    ]

    class Builder:
        def __init__(self, kind):
            built.append((kind, threading.get_ident()))
            self.kind = kind

        def compile(self, device, start, end):
            seen.append((self.kind, threading.get_ident()))
            return [(self.kind, device, start, end)]

    monkeypatch.setattr(qwen4_ane_prefill._Bank, "builder", lambda bank: Builder(bank.kind))
    context = qwen4_ane_prefill._PrefillPreparation(512, 2048, 16, banks)
    with context.start(mx.zeros((1, 128, 2), mx.bfloat16)) as split:
        assert split is None
    assert not built
    with context.start(mx.zeros((1, 800, 2), mx.bfloat16)) as split:
        assert split == 16
        assert banks[0].program(0) == ("vz", 0, 0, 1)
        assert banks[2].program(0) == ("shared", 0, 0, 1)
    assert model._omlx_qwen4_ane_layout["loaded"] == [1, 1, 0, 0]
    with context.start(mx.zeros((1, 1347, 2), mx.bfloat16)):
        assert banks[1].program(0) == ("out", 0, 0, 1)
    with context.start(mx.zeros((1, 1347, 2), mx.bfloat16)) as split:
        assert split is None
    assert model._omlx_ane_resident_program_count == 3
    assert [kind for kind, _ in built] == ["vz", "shared", "out"]
    assert all(worker == owner for _, worker in built)
    assert len(seen) == 3 and all(worker != owner for _, worker in seen)
    assert all(bank.pending is None for bank in banks)


def test_prefill_compile_error_does_not_publish_or_leave_pending_jobs(monkeypatch):
    class Backend:
        _omlx_ane_resident_program_count = 0
        _omlx_qwen4_ane_layout = {"loaded": [0, 0, 0, 0]}

    class FailingBuilder:
        def compile(self, *args):
            raise ValueError("compile error")

    model = Backend()
    bank = qwen4_ane_prefill._Bank([model], "vz", 2048, model)
    monkeypatch.setattr(bank, "builder", FailingBuilder)
    context = qwen4_ane_prefill._PrefillPreparation(512, 2048, 16, [bank])
    with (
        pytest.raises(ValueError, match="compile error"),
        context.start(mx.zeros((1, 800, 2), mx.float16)),
    ):
        bank.program(0)
    assert bank.pending is None and bank.programs is None
    assert model._omlx_ane_resident_program_count == 0


def test_ane_preparation_skips_short_or_dense_query_blocks(monkeypatch):
    class Owner:
        _omlx_ane_resident_program_count = 0
        _omlx_qwen4_ane_layout = {"loaded": [0, 0, 0, 0]}

    class Attention:
        def _gathered_text_prefill_eligible(self, hidden, mask, cache, positions, rotation, verify):
            return cache + hidden.shape[1] > 2048

    class Builder:
        def compile(self, device, start, end):
            return ["query"]

    owner = Owner()
    bank = qwen4_ane_prefill._Bank([owner], "query", 2048, owner)
    monkeypatch.setattr(bank, "builder", Builder)
    context = qwen4_ane_prefill._PrefillPreparation(512, 2048, 16, [bank])
    for rows, offset in ((1347, 0), (1023, 4000)):
        with context.start(mx.zeros((1, rows, 2), mx.bfloat16), Attention(), cache=offset) as split:
            assert split is None and bank.pending is None
    with context.start(mx.zeros((1, 1347, 2), mx.bfloat16), Attention(), cache=2000) as split:
        assert split == 16
        assert bank.pending is not None
        assert bank.program(0) == "query"
    assert owner._omlx_qwen4_ane_layout["loaded"] == [0, 0, 0, 1]
