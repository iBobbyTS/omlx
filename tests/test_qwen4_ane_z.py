# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import mlx.core as mx
import pytest

from omlx.patches import qwen4_ane_z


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
