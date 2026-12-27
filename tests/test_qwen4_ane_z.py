# SPDX-License-Identifier: Apache-2.0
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
