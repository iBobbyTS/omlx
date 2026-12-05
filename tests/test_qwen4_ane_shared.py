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
