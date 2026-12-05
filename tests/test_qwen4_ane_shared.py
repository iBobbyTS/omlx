# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import mlx.core as mx

from omlx.patches import qwen4_ane_shared


def test_shared_ane_path_is_limited_to_ordinary_prefill_for_the_installed_expert(monkeypatch):
    calls = []

    class Expert:
        def __call__(self, inputs, target_verify=False):
            calls.append(("gpu", target_verify))
            return inputs

    def planar(packed, program):
        calls.append(("ane", False))
        assert packed.shape == (8, 32)
        return packed + 2

    monkeypatch.setattr(qwen4_ane_shared.ane, "_ext", SimpleNamespace(ane_planar=planar))
    qwen4_ane_shared._install_shared_dispatch(Expert)
    untouched = Expert()
    candidate = Expert()
    candidate._omlx_ane_prefill_state = qwen4_ane_shared.SharedProjection(object(), 32, 0)
    with mx.stream(mx.cpu):
        tile = mx.ones((1, 32, 8), dtype=mx.bfloat16)
        tail = tile[:, :1]
        assert candidate(tile, target_verify=True) is tile
        assert candidate(tail) is tail
        assert untouched(tile) is tile
        assert mx.all(candidate(tile) == 3).item()
    assert calls == [("gpu", True), ("gpu", False), ("gpu", False), ("ane", False)]


def test_shared_bank_compiles_affine_experts_and_shares_one_dispatch_lock(monkeypatch):
    monkeypatch.setenv("OMLX_QWEN4_ANE_BANK", "1")
    monkeypatch.setenv("OMLX_QWEN4_ANE_SHARED_LAYERS", "2")
    monkeypatch.setenv("OMLX_QWEN4_ANE_SHARED_TILE", "32")

    class Expert:
        def __call__(self, x):
            return x

    first, incompatible, second = Expert(), Expert(), Expert()
    experts = [first, incompatible, second]
    layers = [SimpleNamespace(mlp=SimpleNamespace(shared_expert=expert)) for expert in experts]
    model = SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace(layers=layers)))
    programs = [object(), object()]
    added = []

    def compile_bank(instance, start, stop):
        assert (instance, start, stop) == (0, 0, 2)
        return programs

    bank = SimpleNamespace(add=lambda *weights: added.append(weights), compile=compile_bank)
    monkeypatch.setattr(qwen4_ane_shared.ane, "is_native_available", lambda: True)
    monkeypatch.setattr(
        qwen4_ane_shared.ane, "_ext", SimpleNamespace(ane_available=lambda: True)
    )
    monkeypatch.setattr(qwen4_ane_shared.ane, "ane_fused_bank_builder", lambda tile: bank)
    monkeypatch.setattr(
        qwen4_ane_shared, "_dequantize_shared",
        lambda expert: None if expert is incompatible else [expert] * 3,
    )
    qwen4_ane_shared.configure_qwen4_ane_shared(model)

    assert added == [(first,) * 3, (second,) * 3]
    assert model._omlx_ane_mlp_prefill_count == 2
    assert not hasattr(incompatible, "_omlx_ane_prefill_state")
    left, right = first._omlx_ane_prefill_state, second._omlx_ane_prefill_state
    assert (left.model, right.model) == tuple(programs)
    assert (left.layer_index, right.layer_index) == (0, 2)
    assert left.bank_lock is not None and left.bank_lock is right.bank_lock
