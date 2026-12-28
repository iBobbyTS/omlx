# SPDX-License-Identifier: Apache-2.0
"""Bit-exactness and routing tests for the fused one-token routed experts."""

from __future__ import annotations

import json
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

import omlx.patches.qwen35_moe_routed_decode as routed
from omlx.patches import moe_expert_offload, qwen35_moe_weighted_sum, qwen4_ane_prefill
from omlx.patches.moe_expert_offload import OffloadSwitchGLU, apply_moe_expert_offload

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")

EXPERTS = 32


class _FakeQwen4Model:
    pass


_FakeQwen4Model.__module__ = "mlx_vlm.models.qwen4_exp.qwen4_exp"


@pytest.fixture(autouse=True)
def _patched_block(monkeypatch):
    """Apply router + routed patches, restore the class afterwards."""
    from mlx_vlm.models.qwen3_5_moe import language as vlm_moe

    from omlx.patches.qwen35_moe_router import apply_qwen35_moe_router_patch

    cls = vlm_moe.Qwen3_5MoeSparseMoeBlock
    apply_qwen35_moe_router_patch()  # process-wide and idempotent
    assert cls._omlx_router_fused
    call = cls.__call__
    original = getattr(call, "_omlx_routed_decode_original", call)
    monkeypatch.setattr(routed, "_DISABLED", False)
    monkeypatch.setattr(routed, "_PROVEN", False)
    cls.__call__ = original
    if "_omlx_routed_decode" in cls.__dict__:
        delattr(cls, "_omlx_routed_decode")
    assert routed.apply_qwen35_moe_routed_decode_patch()
    yield cls
    cls.__call__ = original
    cls._omlx_router_fused = True
    if "_omlx_routed_decode" in cls.__dict__:
        delattr(cls, "_omlx_routed_decode")


def _block(
    hidden,
    inter,
    top_k=10,
    bits=4,
    group_size=64,
    seed=0,
    experts=EXPERTS,
    quantized_shared=True,
    dtype=mx.bfloat16,
    fuse=True,
):
    """A block laid out like Qwen3.8-Flash-Next oQ: quantized routed experts,
    8-bit shared expert (gs128 where the shape allows), 8-bit gs64
    shared-expert gate, ``dtype`` router. ``quantized_shared=False`` keeps the
    shared expert and its gate in ``dtype``."""
    from mlx_vlm.models.qwen3_5_moe.language import Qwen3_5MoeSparseMoeBlock

    from omlx.patches.qwen35_moe_gate_up import apply_qwen35_moe_gate_up_fusion

    mx.random.seed(seed)
    args = SimpleNamespace(
        hidden_size=hidden,
        moe_intermediate_size=inter,
        shared_expert_intermediate_size=inter,
        num_experts=experts,
        num_experts_per_tok=top_k,
        norm_topk_prob=True,
    )
    block = Qwen3_5MoeSparseMoeBlock(args)
    block.set_dtype(dtype)
    sm = block.switch_mlp
    for name in ("gate_proj", "up_proj", "down_proj"):
        setattr(sm, name, getattr(sm, name).to_quantized(group_size, bits))
    if quantized_shared:
        shared = block.shared_expert
        shared_gs = 128 if hidden % 128 == 0 and inter % 128 == 0 else 64
        for name in ("gate_proj", "up_proj", "down_proj"):
            setattr(
                shared, name, nn.QuantizedLinear.from_linear(getattr(shared, name), shared_gs, 8)
            )
        block.shared_expert_gate = nn.QuantizedLinear.from_linear(block.shared_expert_gate, 64, 8)
    block.eval()
    if not fuse:
        mx.eval(block.parameters())
        return block
    model = _FakeQwen4Model()
    model.named_modules = lambda: [("mlp.switch_mlp", sm)]
    assert apply_qwen35_moe_gate_up_fusion(model) == 1
    mx.eval(block.parameters())
    return block


def _pair(block, x):
    routed._DISABLED = True
    ref = block(x)
    mx.eval(ref)
    routed._DISABLED = False
    out = block(x)
    mx.eval(out)
    return ref, out


def _same_bits(a, b):
    return a.shape == b.shape and mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item()


@pytest.mark.parametrize(
    "hidden,inter,bits,group_size",
    [
        (2560, 640, 5, 64),  # Qwen3.8-Flash-Next oQ5e
        (1024, 640, 4, 64),
        (1024, 320, 5, 32),
        (1024, 384, 6, 128),
        (1024, 320, 8, 64),
    ],
)
def test_fused_decode_is_bit_identical(hidden, inter, bits, group_size, monkeypatch):
    calls = []
    fused = routed.routed_decode
    monkeypatch.setattr(
        routed, "routed_decode", lambda *a: calls.append(1) or fused(*a)
    )
    block = _block(hidden, inter, bits=bits, group_size=group_size)
    for step in range(6):
        x = (mx.random.normal((1, 1, hidden)) * (0.5 + step)).astype(mx.bfloat16)
        assert routed.routed_decode_plan(block, x).fold
        ref, out = _pair(block, x)
        assert _same_bits(ref, out)
    assert len(calls) == 6
    assert not routed._DISABLED


def test_bf16_shared_expert_stays_composed_and_bit_identical():
    block = _block(1024, 640, bits=5, quantized_shared=False)
    for step in range(4):
        x = (mx.random.normal((1, 1, 1024)) * (0.5 + step)).astype(mx.bfloat16)
        plan = routed.routed_decode_plan(block, x)
        assert not plan.fold
        assert not routed._topk_folds(plan, block.gate(x))
        ref, out = _pair(block, x)
        assert _same_bits(ref, out)
    assert routed._PROVEN and not routed._DISABLED


@pytest.mark.parametrize("bits", [3, 4, 5])
def test_fp32_kernels_match_mlx_mat_vecs(bits):
    """BF16 outputs hide one-ulp FP32 differences, so run both launches in
    FP32 against MLX's FP32 mat-vecs: the gate+up rows after SwiGLU of the
    experts and the shared expert plus the gate row, then every down row
    read through the combine (a one-hot score with the gate at sigmoid 0
    reads one expert; zero scores with the gate at sigmoid 1 the shared one)."""
    from mlx_vlm.models.activations import swiglu

    hidden, inter, gs, top_k = 2560, 640, 64, 10
    f32 = mx.float32
    mx.random.seed(40 + bits)

    def quantized(shape, group_size, b):
        return mx.quantize(mx.random.normal(shape) * 0.05, group_size, b)

    def qmm(x, weights, group_size, b):
        return mx.quantized_matmul(x, *weights, transpose=True, group_size=group_size, bits=b)

    experts_gate_up = quantized((EXPERTS, 2 * inter, hidden), gs, bits)
    experts_down = quantized((EXPERTS, hidden, inter), gs, bits)
    shared_gate, shared_up = quantized((inter, hidden), 128, 8), quantized((inter, hidden), 128, 8)
    shared_down = quantized((hidden, inter), 128, 8)
    gate_row = quantized((1, hidden), 64, 8)
    fmt = routed._Format
    gate_up_kernel = routed._gate_up_kernel(
        fmt(bits, gs, True), fmt(8, 128, True), fmt(8, 64, True)
    )
    down_kernel = routed._down_kernel(fmt(bits, gs, False), fmt(8, 128, False))
    for step in range(3):
        x = mx.random.normal((1, 1, hidden)) * (0.5 + step)
        ids = mx.random.permutation(EXPERTS)[:top_k].astype(mx.uint32)
        routed_gate_up = mx.gather_qmm(
            mx.expand_dims(x, (-2, -3)), *experts_gate_up, rhs_indices=ids.reshape(1, 1, top_k),
            transpose=True, group_size=gs, bits=bits, sorted_indices=False,
        )
        gate, up = mx.split(routed_gate_up, 2, axis=-1)
        ref_h = mx.concatenate([
            swiglu(gate, up).reshape(-1),
            swiglu(qmm(x, shared_gate, 128, 8), qmm(x, shared_up, 128, 8)).reshape(-1),
            qmm(x, gate_row, 64, 8).reshape(-1),
        ])
        h = gate_up_kernel(
            inputs=[x, *experts_gate_up, ids, *shared_gate, *shared_up, *gate_row],
            template=[
                ("T", f32), ("K", hidden), ("NI", inter), ("RPS", 2), ("NSG", 2), ("NS", inter),
                ("TOPK", top_k),
            ],
            grid=(32, 2 * (1 + inter // 4 + top_k * inter // 4), 1),
            threadgroup=(32, 2, 1),
            output_shapes=[ref_h.shape],
            output_dtypes=[f32],
        )[0]
        assert mx.array_equal(h.view(mx.uint32), ref_h.view(mx.uint32)).item()

        ref_down = mx.gather_qmm(
            mx.expand_dims(h[: top_k * inter].reshape(top_k, inter), -2), *experts_down,
            rhs_indices=ids, transpose=True, group_size=gs, bits=bits, sorted_indices=False,
        ).reshape(top_k, hidden)
        ref_shared = qmm(h[top_k * inter : -1], shared_down, 128, 8)
        for j in range(top_k + 1):
            scores = (mx.arange(top_k) == j).astype(f32)
            saturated_gate = mx.array([-1e30 if j < top_k else 1e30], f32)
            row = down_kernel(
                inputs=[
                    mx.concatenate([h[:-1], saturated_gate]), *experts_down, *shared_down, ids,
                    scores,
                ],
                template=[
                    ("T", f32), ("K", inter), ("N", hidden), ("RPS", routed._down_rows(1)),
                    ("KS", inter), ("NPART", top_k + 1), ("TOPK", top_k),
                ],
                grid=(32, (top_k + 1) * hidden // routed._down_rows(1), 1),
                threadgroup=(32, top_k + 1, 1),
                output_shapes=[(hidden,)],
                output_dtypes=[f32],
            )[0]
            # The +0 folds of the combine turn -0 into +0, so compare values.
            assert mx.array_equal(row, ref_down[j] if j < top_k else ref_shared).item()


@pytest.mark.parametrize("bits", [3, 4, 5])
def test_fp32_folded_routing_matches_the_routing_launch(bits):
    """The gate+up launch that selects its rows' experts itself, in FP32 (BF16
    outputs hide one-ulp differences): per row, the selection and scores of
    the routing launch, and the gate+up rows of the launch fed with them.
    Router logits repeat, so probabilities tie."""
    from omlx.patches import qwen35_moe_router as router

    hidden, inter, gs, experts, rows, top_k = 1024, 384, 64, 128, 3, 10
    f32 = mx.float32
    mx.random.seed(50 + bits)

    def quantized(shape, group_size, b):
        return mx.quantize(mx.random.normal(shape) * 0.05, group_size, b)

    experts_gate_up = quantized((experts, 2 * inter, hidden), gs, bits)
    shared = quantized((inter, hidden), 128, 8) + quantized((inter, hidden), 128, 8)
    gate_row = quantized((1, hidden), 64, 8)
    fmt = routed._Format
    formats = (fmt(bits, gs, True), fmt(8, 128, True), fmt(8, 64, False))
    x = mx.random.normal((rows, hidden))
    logits = mx.random.normal((rows, experts // 2)) * 2
    logits = mx.concatenate([logits, logits[:, ::-1]], axis=-1)
    template = [
        ("T", f32), ("K", hidden), ("NI", inter), ("RPS", 2), ("NSG", 2), ("NS", inter),
        ("TOPK", top_k),
    ]
    width = top_k * inter + inter + 1
    blocks = 1 + inter // 4 + top_k * inter // 4
    h, inds, scores = routed._gate_up_topk_kernel(*formats)(
        inputs=[x, *experts_gate_up, logits, *shared, *gate_row],
        template=template + [("NE", experts), ("M", rows), ("YW", width)],
        grid=(32, 2 * blocks * rows, 1),
        threadgroup=(32, 2, 1),
        output_shapes=[(rows, width), (rows, top_k), (rows, top_k)],
        output_dtypes=[f32, mx.uint32, f32],
    )
    router.softmax_topk_rows(logits.astype(mx.bfloat16), top_k)
    ref_inds, ref_scores = router._SOFTMAX_TOPK_ROWS_KERNEL(
        inputs=[logits],
        template=[("T", f32), ("NE", experts), ("K", top_k)],
        grid=(32, rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows, top_k), (rows, top_k)],
        output_dtypes=[mx.uint32, f32],
    )
    assert mx.array_equal(inds, ref_inds).item()
    assert mx.array_equal(scores.view(mx.uint32), ref_scores.view(mx.uint32)).item()
    for r in range(rows):
        ref_h = routed._gate_up_kernel(*formats)(
            inputs=[x[r], *experts_gate_up, ref_inds[r], *shared, *gate_row],
            template=template,
            grid=(32, 2 * blocks, 1),
            threadgroup=(32, 2, 1),
            output_shapes=[(width,)],
            output_dtypes=[f32],
        )[0]
        assert mx.array_equal(h[r].view(mx.uint32), ref_h.view(mx.uint32)).item()


def test_experts_past_the_bound_view_are_read_from_the_stacked_weights():
    """The kernels bind a one-expert view and index the rest; a view copied
    out of the stacked buffer would read the wrong bytes for high experts."""
    from omlx.patches.qwen35_moe_router import fused_moe_combine

    block = _block(1024, 320, bits=5, experts=128)
    plan = routed.routed_decode_plan(block, mx.zeros((1, 1, 1024), mx.bfloat16))
    assert all(o.shape[0] == 1 for o in plan.gate_up_operands + plan.down_operands)
    for ids in (list(range(118, 128)), [127, 0, 116, 64, 1, 126, 3, 115, 7, 100]):
        x = mx.random.normal((1, 1, 1024)).astype(mx.bfloat16)
        inds = mx.array(ids, dtype=mx.uint32).reshape(1, 1, 10)
        scores = mx.softmax(mx.random.normal((1, 1, 10)), axis=-1).astype(mx.bfloat16)
        shared = block["shared_expert"](x)
        gate = block["shared_expert_gate"](x)
        ref = fused_moe_combine(block.switch_mlp(x, inds), scores, shared, gate)
        out = routed.routed_decode(plan, x, inds, scores, shared, gate)
        mx.eval(ref, out)
        assert _same_bits(ref, out)


def test_tied_router_logits_route_like_the_served_block():
    """Duplicated router rows give exactly tied probabilities; ties must pick
    the same experts, in the same order, with the same scores as the served
    router launches."""
    from omlx.patches.qwen35_moe_router import router_logits_row, softmax_topk_row

    block = _block(1024, 320, bits=5, experts=128)
    rows = block.gate.weight[:16]
    block.gate.weight = mx.concatenate([rows] * 8)[mx.random.permutation(128)]
    mx.eval(block.gate.weight)
    for step in range(8):
        x = (mx.random.normal((1, 1, 1024)) * (0.5 + step)).astype(mx.bfloat16)
        # Both router launches engage: the gemv and the softmax + top-k.
        assert router_logits_row(x, block.gate.weight) is not None
        assert softmax_topk_row(block.gate(x), 10) is not None
        ref, out = _pair(block, x)
        assert _same_bits(ref, out)



@pytest.mark.parametrize(
    "bits,top_k,dtype",
    [
        (4, 8, mx.bfloat16),
        (5, 10, mx.float16),
        (6, 10, mx.bfloat16),
        (8, 8, mx.float16),
    ],
)
def test_fast_down_and_top8_are_bit_identical(dtype, top_k, bits):
    """Qwen3.5/3.6-35B-A3B layout: hidden 2048 and intermediate 512 put the
    down projection on ``qmv_fast`` too."""
    block = _block(1024, 512, bits=bits, top_k=top_k, dtype=dtype)
    for step in range(8):
        x = (mx.random.normal((1, 1, 1024)) * (0.5 + step)).astype(dtype)
        plan = routed.routed_decode_plan(block, x)
        assert plan.fold and plan.dtype == dtype and plan.top_k == top_k
        ref, out = _pair(block, x)
        assert _same_bits(ref, out)
    assert not routed._DISABLED


@pytest.mark.parametrize(
    "quantized_shared,dtype", [(True, mx.float16), (False, mx.bfloat16)]
)
def test_top8_routing_folded_into_gate_up_is_bit_identical(dtype, quantized_shared):
    """128 experts select inside the gate+up launch; an unquantized shared
    expert runs composed and enters the combine."""
    block = _block(
        1024, 512, top_k=8, experts=128, quantized_shared=quantized_shared, dtype=dtype
    )
    for step in range(4):
        x = (mx.random.normal((1, 1, 1024)) * (0.5 + step)).astype(dtype)
        plan = routed.routed_decode_plan(block, x)
        assert plan.fold == quantized_shared
        assert routed._topk_folds(plan, block.gate(x))
        ref, out = _pair(block, x)
        assert _same_bits(ref, out)
    assert routed._PROVEN and not routed._DISABLED


def test_mismatched_dtypes_keep_the_composed_body():
    block = _block(1024, 512, top_k=8, dtype=mx.float16)
    x = mx.zeros((1, 1, 1024), mx.float16)
    # A router of another dtype runs as the block's own linear.
    gate = block.gate["weight"]
    block.gate["weight"] = gate.astype(mx.bfloat16)
    assert routed.routed_decode_plan(block, x).router_logits is None
    block.gate["weight"] = gate
    assert routed.routed_decode_plan(block, x.astype(mx.bfloat16)) is None
    down = block.switch_mlp.down_proj
    down["scales"] = down["scales"].astype(mx.bfloat16)
    down["biases"] = down["biases"].astype(mx.bfloat16)
    assert routed.routed_decode_plan(block, x) is None


@pytest.mark.parametrize(
    "owner,names",
    [
        ("switch_mlp", ("gate_up_proj", "down_proj")),
        ("shared_expert", ("gate_proj", "up_proj", "down_proj")),
    ],
)
def test_plan_follows_replaced_weights(owner, names):
    block = _block(1024, 320, bits=5)
    x = mx.random.normal((1, 1, 1024)).astype(mx.bfloat16)
    first = routed.routed_decode_plan(block, x)
    donor = _block(1024, 320, bits=5, seed=7)
    for name in names:
        for key in ("weight", "scales", "biases"):
            block[owner][name][key] = donor[owner][name][key]
    assert routed.routed_decode_plan(block, x) is not first
    ref, out = _pair(block, x)
    assert _same_bits(ref, out)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hidden": 960, "inter": 320},  # gate+up would take qmv
        {"hidden": 1024, "inter": 320, "top_k": 6},
        {"hidden": 1024, "inter": 320, "bits": 2},
    ],
)
def test_ineligible_shapes_keep_the_composed_body(kwargs):
    block = _block(**kwargs)
    hidden = kwargs["hidden"]
    x = mx.random.normal((1, 1, hidden)).astype(mx.bfloat16)
    assert routed.routed_decode_plan(block, x) is None


def test_prefill_verify_and_float_rows_keep_the_composed_body():
    block = _block(1024, 320)
    assert routed.routed_decode_plan(block, mx.zeros((1, 4, 1024), dtype=mx.bfloat16)) is None
    assert routed.routed_decode_plan(block, mx.zeros((2, 1, 1024), dtype=mx.bfloat16)) is None
    assert routed.routed_decode_plan(block, mx.zeros((1, 1, 1024), dtype=mx.float16)) is None
    x = mx.random.normal((1, 5, 1024)).astype(mx.bfloat16)
    ref, out = _pair(block, x)
    assert _same_bits(ref, out)


def test_block_without_gate_up_fusion_is_not_routed():
    from mlx_vlm.models.qwen3_5_moe.language import Qwen3_5MoeSparseMoeBlock

    args = SimpleNamespace(
        hidden_size=1024,
        moe_intermediate_size=320,
        shared_expert_intermediate_size=320,
        num_experts=EXPERTS,
        num_experts_per_tok=10,
        norm_topk_prob=True,
    )
    block = Qwen3_5MoeSparseMoeBlock(args)
    block.set_dtype(mx.bfloat16)
    x = mx.zeros((1, 1, 1024), dtype=mx.bfloat16)
    assert routed.routed_decode_plan(block, x) is None


def test_kernel_failure_falls_back_once(monkeypatch):
    block = _block(1024, 320)
    x = mx.random.normal((1, 1, 1024)).astype(mx.bfloat16)
    routed._DISABLED = True
    ref = block(x)
    routed._DISABLED = False

    def broken(*args):
        raise RuntimeError("no pipeline")

    monkeypatch.setattr(routed, "routed_decode", broken)
    out = block(x)
    mx.eval(ref, out)
    assert _same_bits(ref, out)
    assert routed._DISABLED
    assert routed.routed_decode_plan(block, x) is None


def test_apply_requires_the_fused_router(_patched_block):
    cls = _patched_block
    del cls._omlx_routed_decode
    cls._omlx_router_fused = False
    assert not routed.apply_qwen35_moe_routed_decode_patch()


def test_apply_is_idempotent(_patched_block):
    cls = _patched_block
    call = cls.__call__
    assert routed.apply_qwen35_moe_routed_decode_patch()
    assert cls.__call__ is call


def test_reload_after_mtp_keeps_the_verify_window(monkeypatch, _patched_block):
    """A model without MTP loads first, then one with MTP applies the router again."""
    from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward

    from omlx.patches import qwen35_moe_router, qwen35_verify_qmm

    monkeypatch.setattr(
        Qwen3_5BatchInvariantForward, "_feed_forward", lambda self, block, x: block(x)
    )
    qwen35_moe_router._ensure_vlm_verify_patch()
    routed._ensure_verify_window_patch(_patched_block)
    qwen35_verify_qmm._patch_verify_swiglu()
    patched = Qwen3_5BatchInvariantForward._feed_forward
    qwen35_moe_router._ensure_vlm_verify_patch()
    assert Qwen3_5BatchInvariantForward._feed_forward is patched



def _offloaded_block(tmp_path, fraction, **kw):
    block = _block(fuse=False, **kw)
    tensors = {
        f"mlp.switch_mlp.{proj}.{field}": getattr(block.switch_mlp, proj)[field]
        for proj in ("gate_proj", "up_proj", "down_proj")
        for field in ("weight", "scales", "biases")
    }
    mx.save_safetensors(str(tmp_path / "model.safetensors"), tensors)
    holder = nn.Module()
    holder.mlp = block
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    assert apply_moe_expert_offload(holder, tmp_path, resident_fraction=fraction, mtp_resident=True) == 1
    assert isinstance(block.switch_mlp, OffloadSwitchGLU)
    assert block.switch_mlp.cache.gate_rows == kw.get("inter")
    return block


def _offloaded_chain(tmp_path, fraction, layers, **kw):
    holder = nn.Module()
    holder.layers = [nn.Module() for _ in range(layers)]
    tensors = {}
    for i, layer in enumerate(holder.layers):
        layer.mlp = _block(fuse=False, seed=i, **kw)
        for proj in ("gate_proj", "up_proj", "down_proj"):
            for field in ("weight", "scales", "biases"):
                tensors[f"layers.{i}.mlp.switch_mlp.{proj}.{field}"] = getattr(
                    layer.mlp.switch_mlp, proj
                )[field]
    mx.save_safetensors(str(tmp_path / "model.safetensors"), tensors)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    assert apply_moe_expert_offload(holder, tmp_path, resident_fraction=fraction, mtp_resident=True) == layers
    return [layer.mlp for layer in holder.layers]


def _rowwise(blocks, x):
    rows = []
    for r in range(x.shape[1]):
        ref = x[:, r : r + 1]
        for block in blocks:
            ref = ref + block(ref)
        rows.append(ref)
    return mx.concatenate(rows, axis=1)


@pytest.mark.parametrize("fraction", [0.5, 1.0])
@pytest.mark.parametrize("bits,group_size", [(4, 64), (5, 64)])
def test_offloaded_decode_matches_resident_fused_decode(
    tmp_path, fraction, bits, group_size, monkeypatch
):
    fused = []
    offload = routed.offload_routed
    monkeypatch.setattr(
        routed,
        "offload_routed",
        lambda *a: (lambda y: fused.append(y is not None) or y)(offload(*a)),
    )
    kw = dict(hidden=1024, inter=320, experts=128, bits=bits, group_size=group_size)
    resident = _block(**kw)
    off = _offloaded_block(tmp_path, fraction, **kw)
    cache = off.switch_mlp.cache
    mx.random.seed(7)
    for rows in (1, 1, 2, 1, 3, 1, 4) * 8:
        x = mx.random.normal((1, rows, 1024)).astype(mx.bfloat16)
        out = off(x)
        assert not routed.offload_check_pending()
        ref = mx.concatenate([resident(x[:, r : r + 1]) for r in range(rows)], axis=1)
        mx.eval(ref, out)
        assert _same_bits(ref, out)
    assert all(fused)
    if fraction < 1.0:
        assert cache.misses > cache.capacity
    else:
        assert cache.warm


@pytest.mark.parametrize("workers", [1, 12])
@pytest.mark.parametrize("order", ["model", "reversed"])
@pytest.mark.parametrize("fraction", [0.5, 1.0])
def test_offloaded_chain_checks_routes_one_layer_late(
    tmp_path, fraction, order, workers, monkeypatch
):
    monkeypatch.setattr(moe_expert_offload, "_IO_WORKERS", workers)
    moe_expert_offload._shutdown_io_pool()
    kw = dict(hidden=1024, inter=320, experts=128)
    resident = [_block(seed=i, **kw) for i in range(3)]
    chain = _offloaded_chain(tmp_path, fraction, 3, **kw)
    if order == "reversed":
        resident, chain = resident[::-1], chain[::-1]
    mx.random.seed(11)
    deferred = 0
    for rows in (1, 1, 2, 1, 3, 1, 4, 2) * 5:
        x = mx.random.normal((1, rows, 1024)).astype(mx.bfloat16)
        out = x
        with routed.offload_check_scope():
            for block in chain:
                out = out + block(out)
                deferred += routed.offload_check_pending()
        assert not routed.offload_check_pending()
        ref = _rowwise(resident, x)
        mx.eval(ref, out)
        assert _same_bits(ref, out)
    assert deferred
    if fraction < 1.0:
        assert chain[0].switch_mlp.cache.misses > chain[0].switch_mlp.cache.capacity
    moe_expert_offload._shutdown_io_pool()


def test_offloaded_decode_skips_the_readback_once_warm(tmp_path, monkeypatch):
    off = _offloaded_block(tmp_path, 1.0, hidden=1024, inter=320)
    cache = off.switch_mlp.cache
    mx.random.seed(3)
    while not cache.warm:
        mx.eval(off(mx.random.normal((1, 1, 1024)).astype(mx.bfloat16)))
    hits = cache.hits
    monkeypatch.setattr(mx.array, "tolist", lambda self: pytest.fail("read the routes back"))
    mx.eval(off(mx.random.normal((1, 1, 1024)).astype(mx.bfloat16)))
    assert cache.hits == hits


def test_offloaded_window_past_capacity_leaves_the_block_body(tmp_path):
    kw = dict(hidden=1024, inter=320, experts=128)
    resident = _block(**kw)
    off = _offloaded_block(tmp_path, 0.25, **kw)
    mx.random.seed(13)
    x = mx.random.normal((1, 8, 1024)).astype(mx.bfloat16)
    assert routed.offload_routed(off, x) is None
    out, ref = off(x), resident(x)
    mx.eval(out, ref)
    assert _same_bits(ref, out)
    assert routed.offload_routed(off, x[:, :3]) is not None


def test_offloaded_partial_native_read_releases_all_claimed_slots(tmp_path):
    block = _offloaded_block(tmp_path, 0.25, hidden=1024, inter=320, experts=64)
    cache = block.switch_mlp.cache
    fill = list(range(cache.capacity))
    routed._ensure_routes(cache, fill, inplace=True)
    layout = cache.stacked
    try:
        cache.stacked = [*layout[:-1], (layout[-1][0], 1 << 42, layout[-1][2])]
        with pytest.raises(RuntimeError, match="Expert slot read"):
            routed._ensure_routes(cache, [32, 33], inplace=True)
        assert not routed.offload_check_pending()
        assert cache.map[32:34].tolist() == [-1, -1]
        assert len(cache.free) == 2
        assert len(cache.slot_of) == cache.capacity - 2
    finally:
        cache.stacked = layout
    routed._ensure_routes(cache, [32, 33], inplace=True)
    assert cache.map[32:34].tolist() == [cache.slot_of[32], cache.slot_of[33]]
    assert not cache.free


@pytest.mark.parametrize("capacity", [8, 12, 16, 24, 32])
def test_qwen4_prefill_slots_keep_the_full_table_arithmetic(tmp_path, capacity):
    kw = dict(hidden=1024, inter=256, top_k=8, experts=64, group_size=64)
    reference = _block(**kw).switch_mlp
    off = _offloaded_block(tmp_path, capacity / 64, **kw).switch_mlp
    mx.random.seed(41)
    for rows in (7, 8, 31, 32, 33, 67):
        x = mx.random.normal((1, rows, kw["hidden"])).astype(mx.bfloat16)
        # Below the whole-table threshold several chunks already exceed the
        # slot threshold. Above it the last chunk may have a single route.
        rotating = mx.arange(rows * 8).reshape(1, rows, 8) % 64
        concentrated = mx.minimum(mx.arange(rows), 7)[:, None] * 8 + mx.arange(8)
        for indices in (rotating, concentrated[None], rotating % 16):
            desired = reference(x, indices)
            got = off(x, indices)
            mx.eval(desired, got)
            assert _same_bits(desired, got), (capacity, rows)


def test_offloaded_router_at_gemv_limit_matches_resident_multirow_call(tmp_path):
    kw = dict(hidden=1024, inter=256, top_k=8, experts=64)
    resident = _block(**kw)
    block = _offloaded_block(tmp_path, 0.5, **kw)
    mx.random.seed(31)
    x = mx.random.normal((1, 4, 1024)).astype(mx.bfloat16)
    assert routed.offload_routed(block, x) is None
    assert _same_bits(block(x), resident(x))


@pytest.mark.parametrize("hidden, experts", [(512, 64), (1024, 128), (2048, 256)])
def test_qwen4_partial_prompt_and_verified_window_use_their_own_arithmetic(
    tmp_path, hidden, experts
):
    kw = dict(hidden=hidden, inter=hidden // 4, top_k=8, experts=experts)
    resident = _block(**kw)
    block = _offloaded_block(tmp_path, 0.5, **kw)
    mx.random.seed(31)
    x = mx.random.normal((1, 4, hidden)).astype(mx.bfloat16)
    assert routed._build_offload_plan(block).router_logits is not None
    with routed.offload_check_scope(prefill=True):
        tail = block(x)
    assert _same_bits(tail, resident(x))
    with routed.offload_check_scope():
        verified = block(x)
    expected = mx.concatenate([resident(x[:, t : t + 1]) for t in range(4)], axis=1)
    assert _same_bits(verified, expected)


@pytest.mark.parametrize("slots", [8, 12, 16, 24, 32])
def test_wide_verification_reuses_one_workspace_across_layers(tmp_path, slots):
    kw = dict(hidden=1024, inter=256, top_k=8, experts=128)
    resident = [_block(seed=i, **kw) for i in range(3)]
    chain = _offloaded_chain(tmp_path, slots / 128, 3, **kw)
    caches = [v.switch_mlp.cache for v in chain]
    for cache in caches:
        cache.map_stacked_fields()
    work = moe_expert_offload.VerifyWorkspace(caches, 64)
    mx.random.seed(67)
    saved = []
    for rows in (2, 5, 8, 1, 4, 8, 3, 2, 7, 1, 8):
        if rows * 8 <= slots and saved:
            mx.eval(saved[-1][0])
        x = mx.random.normal((1, rows, 1024)).astype(mx.bfloat16)
        out = x
        with routed.offload_check_scope():
            for layer in chain:
                update = routed.offload_routed(layer, out)
                assert update is not None
                out = out + update
        if rows * 8 <= slots:
            mx.eval(out)
        saved.append((out, x))
    for y, sample in reversed(saved):
        ref = _rowwise(resident, sample)
        mx.eval(y, ref)
        assert _same_bits(ref, y)
    assert all(c.verify_workspace is work for c in caches)
    assert all(len(c.slot_of) <= c.capacity for c in caches)
    assert not routed.offload_check_pending()
    assert x.shape[1] == 8
    with routed.offload_check_scope(prefill=True):
        assert routed.offload_routed(chain[0], x) is None
    with routed.offload_check_scope():
        assert routed.offload_routed(chain[0], mx.concatenate([x, x], axis=1)) is None
    original = caches[0].mapped_fields[-1]
    try:
        caches[0].mapped_fields[-1] = original[:-1]
        with (
            pytest.raises(ValueError, match="Invalid mapped expert field"),
            routed.offload_check_scope(),
        ):
            routed.offload_routed(chain[0], x)
        assert not routed.offload_check_pending()
    finally:
        caches[0].mapped_fields[-1] = original
    with routed.offload_check_scope():
        out = routed.offload_routed(chain[0], x)
    assert _same_bits(out + x, _rowwise(resident[:1], x))


@pytest.mark.parametrize(
    "tokens, rows", [(1024, 8), (1153, 12), (1024, 16), (1153, 24), (2048, 32)]
)
def test_streamed_experts_match_the_resident_prefill_reduction(tmp_path, tokens, rows):
    kw = dict(hidden=1024, inter=256, top_k=8, experts=64)
    full = _block(**kw)
    off = _offloaded_block(tmp_path, rows / 64, **kw)
    unmapped = mx.zeros((1, tokens, kw["hidden"]), dtype=mx.bfloat16)
    assert not qwen35_moe_weighted_sum._should_route(off, unmapped, False, 1024)
    off.switch_mlp.cache.map_stacked_fields()
    mx.random.seed(372)
    for length in (tokens, tokens + 1):
        x = mx.random.normal((1, length, kw["hidden"])).astype(mx.bfloat16)
        patch = qwen35_moe_weighted_sum
        assert patch._should_route(off, x, False, 1024)
        assert not patch._should_route(off, x, True, 1024)
        assert not patch._should_route(off, x[:, :512], False, 1024)
        ref = patch._fast_moe(full, x, False)
        got = patch._fast_moe(off, x, False)
        mx.eval(ref, got)
        assert _same_bits(got, ref)


def test_mapped_expert_fields_match_resident_and_reject_partial_fields(tmp_path):
    kw = dict(hidden=1024, inter=256, top_k=8, experts=128)
    resident = _block(**kw)
    block = _offloaded_block(tmp_path, 0.25, **kw)
    cache = block.switch_mlp.cache
    cache.map_stacked_fields()
    assert all(not v.flags.writeable for v in cache.mapped_fields)
    mx.random.seed(107)
    for rows in (4, 3, 1, 2, 4, 1, 4):
        x = mx.random.normal((1, rows, 1024)).astype(mx.bfloat16)
        with routed.offload_check_scope():
            out = routed.offload_routed(block, x)
        reference = mx.concatenate(
            [resident(x[:, i : i + 1]) for i in range(rows)], axis=1
        )
        assert _same_bits(reference, out)
    previous = cache.mapped_fields[-1]
    cache.mapped_fields[-1] = previous[:-1]
    missing = next(e for e in range(cache.n_experts) if e not in cache.slot_of)
    with pytest.raises(ValueError, match="Invalid mapped expert field"):
        routed._ensure_routes(cache, [missing], inplace=True)
    assert cache.map[missing].item() == -1 and missing not in cache.slot_of
    cache.mapped_fields[-1] = previous
    routed._ensure_routes(cache, [missing], inplace=True)
    assert cache.map[missing].item() == cache.slot_of[missing]
    layout = cache.stacked
    cache.stacked = [*layout[:-1], (layout[-1][0], 1 << 42, layout[-1][2])]
    with pytest.raises(ValueError, match="extent"):
        cache.map_stacked_fields()


def test_lazy_wide_output_survives_replacement_of_its_resident_hits(tmp_path):
    kw = dict(hidden=1024, inter=256, top_k=8, experts=128)
    reference = _block(**kw)
    block = _offloaded_block(tmp_path, 0.125, **kw)
    cache = block.switch_mlp.cache
    cache.map_stacked_fields()
    moe_expert_offload.VerifyWorkspace([cache], 64)
    mx.random.seed(921)
    wide = mx.random.normal((1, 8, 1024)).astype(mx.bfloat16)
    routed._ensure_routes(cache, list(range(16)), inplace=True)
    with routed.offload_check_scope():
        warm = routed.offload_routed(block, wide)
    mx.eval(warm)
    hits = cache.hits
    with routed.offload_check_scope():
        delayed = routed.offload_routed(block, wide)
        assert routed.offload_check_pending()
    assert cache.hits > hits
    routed._ensure_routes(cache, list(range(16, 32)), inplace=True)
    different_call = [reference(wide[:, i : i + 1]) for i in range(8)]
    assert _same_bits(delayed, mx.concatenate(different_call, axis=1))


@pytest.mark.parametrize("length", [1024, 1153, 4096])
def test_prefill_and_lazy_verify_single_shared_table(tmp_path, length):
    kw = dict(hidden=1024, inter=256, top_k=8, experts=128)
    ref = _block(**kw)
    block = _offloaded_block(tmp_path, 8 / 128, **kw)
    cache = block.switch_mlp.cache
    cache.map_stacked_fields()
    work = moe_expert_offload.VerifyWorkspace([cache], 64)
    mx.random.seed(877)
    x = mx.random.normal((1, length, 1024)).astype(mx.bfloat16)
    wide = x[:, :8]
    with routed.offload_check_scope():
        first = routed.offload_routed(block, wide)
    prev = cache.misses
    result = qwen35_moe_weighted_sum._fast_moe(block, x, False)
    assert cache.misses - prev > 64
    with routed.offload_check_scope():
        following = routed.offload_routed(block, -wide)
    assert _same_bits(first + wide, _rowwise([ref], wide))
    assert _same_bits(result, qwen35_moe_weighted_sum._fast_moe(ref, x, False))
    assert _same_bits(following - wide, _rowwise([ref], -wide))
    # Only eight experts around the group boundary, with a thin last run.
    indices = mx.broadcast_to(mx.arange(60, 68), (1, length, 8))
    indices[0, -1, -1] = 127
    scores = mx.broadcast_to(mx.array(0.125), indices.shape)
    project = qwen35_moe_weighted_sum._native_switch_weighted_sum
    combine = qwen35_moe_weighted_sum._native_weighted_sum()
    got = project(block.switch_mlp, x, indices, scores, combine)
    expected = project(ref.switch_mlp, x, indices, scores, combine)
    assert _same_bits(got, expected)
    work.finish()


@pytest.mark.parametrize("m4", [False, True])
def test_qwen4_prefill_slots_publish_the_measured_memory_step(tmp_path, monkeypatch, m4):
    kw = dict(hidden=1024, inter=256, top_k=8, experts=128)
    block = _offloaded_block(tmp_path, 8 / 128, **kw)
    cache = block.switch_mlp.cache
    embedding = SimpleNamespace(ngram_embedding=SimpleNamespace(prepare_cpu=lambda _: None))
    layer = SimpleNamespace(ple=SimpleNamespace(ple_embedding=embedding))
    language = SimpleNamespace(
        args=SimpleNamespace(num_experts_per_tok=8),
        model=SimpleNamespace(layers=[None, layer]),
    )
    monkeypatch.setattr(qwen4_ane_prefill, "is_m4_max", lambda: m4)
    qwen4_ane_prefill.prepare_mapped_decode(SimpleNamespace(language_model=language), [cache])
    assert getattr(language, "_omlx_expert_prefill_step", None) == (4096 if m4 else None)
    assert language._omlx_copy_room == (15 if m4 else 7)
    assert cache.verify_workspace.capacity == (128 if m4 else 64)


@pytest.mark.parametrize(
    "slots, workspace, copies", [(49, 64, 7), (64, None, 7), (128, None, 15)]
)
def test_qwen4_copy_budget_includes_shared_verification_slots(
    tmp_path, slots, workspace, copies
):
    blocks = _offloaded_chain(
        tmp_path, 0.5, 2, hidden=128, inter=128, top_k=8, experts=256
    )
    caches = [block.switch_mlp.cache for block in blocks]
    caches[1].release_slots(slots)
    assert [cache.capacity for cache in caches] == [128, slots]
    embedding = SimpleNamespace(ngram_embedding=SimpleNamespace(prepare_cpu=lambda _: None))
    layer = SimpleNamespace(ple=SimpleNamespace(ple_embedding=embedding))
    language = SimpleNamespace(
        args=SimpleNamespace(num_experts_per_tok=8),
        model=SimpleNamespace(layers=[None, layer]),
    )
    qwen4_ane_prefill.prepare_mapped_decode(SimpleNamespace(language_model=language), caches)
    assert language._omlx_copy_room == copies
    for cache in caches:
        assert len(cache.mapped_fields) == 9
        if workspace is None:
            assert cache.verify_workspace is None
        else:
            assert cache.verify_workspace is caches[0].verify_workspace
            assert cache.verify_workspace.capacity == workspace


def test_wide_verification_rejects_partial_shader_substitutions():
    for source in (routed._GATE_UP_ROUTED, routed._DOWN_TAIL):
        missing_route = source.replace("rhs[slot]", "rhs[0]", 1)
        missing_operand = source.replace("w, scales, biases", "w, s, b", 1)
        for changed in (missing_route, missing_operand):
            with pytest.raises(ValueError, match="kernel layout"):
                routed._window_experts(changed)


def test_wide_verification_does_not_attach_part_of_an_incompatible_pool(tmp_path):
    kw = dict(hidden=1024, inter=256, top_k=8, experts=64)
    block = _offloaded_block(tmp_path, 8 / 64, **kw)
    cache = block.switch_mlp.cache
    other = SimpleNamespace(
        _slot_specs=cache._slot_specs, qparams=cache.qparams, n_experts=128, stacked=[]
    )
    with pytest.raises(ValueError, match="Mismatched expert layouts"):
        moe_expert_offload.VerifyWorkspace([cache, other], 64)
    assert cache.verify_workspace is None


@pytest.mark.parametrize("width", [64, 128])
def test_wide_verification_can_omit_per_layer_weight_retention(tmp_path, width):
    kw = dict(hidden=1024, inter=256, top_k=8, experts=128)
    reference = [_block(seed=i, **kw) for i in range(3)]
    chain = _offloaded_chain(tmp_path, 8 / 128, 3, **kw)
    caches = [b.switch_mlp.cache for b in chain]
    for c in caches:
        c.map_stacked_fields()
    work = moe_expert_offload.VerifyWorkspace(caches, width)
    work.share_all(caches)
    assert all(routed._build_offload_plan(b).router_logits is not None for b in chain)
    mx.random.seed(822)
    delayed = []
    for length in (1, 8, 2, width // 8, 1, 5, 4, 7, 3, width // 8 - 1, 1, 1):
        x = mx.random.normal((1, length, 1024)).astype(mx.bfloat16)
        y = x
        with routed.offload_check_scope():
            for layer in chain:
                value = routed.offload_routed(layer, y)
                assert value is not None
                y = y + value
        delayed.append((x, y))
    assert work.previous is not None
    assert not routed.offload_check_pending()
    for i in (2, 1, 0):
        x = mx.random.normal((1, 1024, 1024)).astype(mx.bfloat16)
        got = qwen35_moe_weighted_sum._fast_moe(chain[i], x, False)
        expected = qwen35_moe_weighted_sum._fast_moe(reference[i], x, False)
        assert _same_bits(got, expected)
        for n in (1, 8, 31, 32, 33, 192):
            indices = mx.arange(n * 8).reshape(1, n, 8) % 128
            current = x[:, :n]
            got = chain[i].switch_mlp(current, indices)
            assert caches[i].resident is work.template and not caches[i].slot_of
            assert _same_bits(got, reference[i].switch_mlp(current, indices))
    expected = [_rowwise(reference, x) for x, y in delayed]
    for (_, y), ref in zip(reversed(delayed), reversed(expected)):
        assert _same_bits(y, ref)
    x = mx.random.normal((1, 1, 1024)).astype(mx.bfloat16)
    # Two independent, unsynchronised calls outside the deferred scope.
    first = routed.offload_routed(chain[0], x)
    second = routed.offload_routed(chain[1], -x)
    assert _same_bits(second - x, _rowwise(reference[1:2], -x))
    assert _same_bits(first + x, _rowwise(reference[:1], x))
    work.finish()
    assert all(c.resident is work.template and c._views is None for c in caches)
    assert all(not c.slot_of and c.hits >= 0 and c.misses > 0 for c in caches)
    for triple in work.template.values():
        for array in triple:
            assert not mx.any(array != 0).item()


def test_wide_verification_transient_failure_keeps_the_next_result_valid(tmp_path):
    kw = dict(hidden=1024, inter=256, top_k=8, experts=128)
    reference = _block(**kw)
    block = _offloaded_block(tmp_path, 8 / 128, **kw)
    cache = block.switch_mlp.cache
    work = moe_expert_offload.VerifyWorkspace([cache], 64)
    with pytest.raises(ValueError, match="empty fixed-size"):
        work.share_all([cache])
    cache.map_stacked_fields()
    work.share_all([cache])
    assert routed._build_offload_plan(block).router_logits is not None
    x = mx.random.normal((1, 3, 1024)).astype(mx.bfloat16)
    previous = cache.mapped_fields[-1]
    try:
        cache.mapped_fields[-1] = previous[:-1]
        with pytest.raises(ValueError, match="Invalid mapped expert field"):
            block.switch_mlp(x, mx.arange(24).reshape(1, 3, 8))
        assert cache.resident is work.template and not cache.slot_of
        with (
            pytest.raises(ValueError, match="Invalid mapped expert field"),
            routed.offload_check_scope(),
        ):
            routed.offload_routed(block, x)
    finally:
        cache.mapped_fields[-1] = previous
    assert not routed.offload_check_pending()
    with routed.offload_check_scope():
        actual = routed.offload_routed(block, x)
    assert _same_bits(_rowwise([reference], x), x + actual)


def test_wide_verification_rejects_router_gemv_boundary_before_reading(tmp_path):
    # At K == 16 * N the router cannot use multi-row verify arithmetic.
    kw = dict(hidden=1024, inter=256, top_k=8, experts=64)
    block = _offloaded_block(tmp_path, 8 / 64, **kw)
    cache = block.switch_mlp.cache
    cache.map_stacked_fields()
    work = moe_expert_offload.VerifyWorkspace([cache], 64)
    work.share_all([cache])
    assert routed._build_offload_plan(block).router_logits is None
    with routed.offload_check_scope():
        for width in (3, 8):
            x = mx.zeros((1, width, 1024), mx.bfloat16)
            assert routed.offload_routed(block, x) is None
            assert not routed.offload_check_pending()
    assert not cache.misses and not cache.hits and work.previous is None


@pytest.mark.parametrize("experts,hidden", [(128, 1024), (256, 2048)])
def test_streamed_experts_short_blocks_do_not_allocate_private_slots(
    tmp_path, monkeypatch, experts, hidden
):
    kw = dict(hidden=hidden, inter=hidden // 4, top_k=8, experts=experts)
    reference = _block(**kw).switch_mlp
    switch = _offloaded_block(tmp_path, 8 / experts, **kw).switch_mlp
    cache = switch.cache
    cache.map_stacked_fields()
    work = moe_expert_offload.VerifyWorkspace([cache], 128)
    work.share_all([cache])
    # A worst-case window fills every slot. All source experts differ.
    work.read(cache, list(range(128)))
    assert list(work.lookup[:128]) == list(range(128))

    def unexpected(*args, **kwargs):
        raise AssertionError("Private slots allocated for grouped prefill")

    monkeypatch.setattr(cache, "_allocate", unexpected)
    mx.random.seed(821)
    edge = experts // 2
    for n in (1, 2, 7, 8, 9, 31, 32, 33, edge - 1, edge, edge + 1, 511, 1023):
        x = mx.random.normal((1, n, hidden)).astype(mx.bfloat16)
        flat = mx.arange(n * 8).reshape(1, n, 8)
        concentrated = mx.broadcast_to(mx.arange(8), flat.shape)
        concentrated[0, -1, -1] = experts - 1
        for ids in (flat * 17 % experts, concentrated):
            before = cache.misses
            actual = switch(x, ids)
            assert cache.misses - before >= len(set(ids.flatten().tolist()))
            assert _same_bits(actual, reference(x, ids)), (experts, n)
    assert not cache.slot_of and not cache.hits and cache.resident is work.template


def test_mapped_expert_fields_share_their_shard_but_respect_each_extent(tmp_path):
    path = tmp_path / "experts.bin"
    path.write_bytes(bytes(range(64)))
    regions = {}
    with path.open("rb") as f:
        fd = f.fileno()
        first = SimpleNamespace(n_experts=2, stacked=[(fd, 3, 7), (fd, 34, 2)])
        last = SimpleNamespace(n_experts=2, stacked=[(fd, 56, 4)])
        for cache in (first, last):
            moe_expert_offload.ExpertCache.map_stacked_fields(cache, regions)
        assert list(regions) == [fd]
        assert first.mapped_fields[0].base.obj is last.mapped_fields[0].base.obj
        assert not first.mapped_fields[0].flags.writeable
        last.stacked = [(fd, 57, 4)]
        with pytest.raises(ValueError, match="extent"):
            moe_expert_offload.ExpertCache.map_stacked_fields(last, regions)
    regions.clear()
    assert first.mapped_fields[0].tobytes() == bytes(range(3, 17))
    assert first.mapped_fields[1].tobytes() == bytes(range(34, 38))
    assert last.mapped_fields[0].tobytes() == bytes(range(56, 64))


@pytest.mark.parametrize("width", [2, 3, 4, 5, 7, 8, 16])
def test_paired_verify_matches_independent_rows_across_routing_slots(monkeypatch, width):
    block = _block(2048, 512, top_k=8, bits=4, group_size=64)
    monkeypatch.setattr(routed, "is_m4_max", lambda: False)
    before = routed._build_plan(block)
    monkeypatch.setattr(routed, "is_m4_max", lambda: True)
    after = routed._build_plan(block)
    assert after.window_gate_up_kernel is not before.window_gate_up_kernel
    x = mx.random.normal((width, 2048), dtype=mx.bfloat16)
    scores = mx.softmax(mx.random.normal((width, 8)), axis=-1).astype(x.dtype)
    for ids in (
        [list(range(8)) for _ in range(width)],
        [[(3 * r + j) % 20 for j in range(8)] for r in range(width)],
        [list(range((r % 4) * 8, (r % 4 + 1) * 8)) for r in range(width)],
    ):
        indices = mx.array(ids, dtype=mx.uint32)
        ref = routed.routed_window(before, x, indices, scores)
        paired = routed.routed_window(after, x, indices, scores)
        assert _same_bits(ref, paired)
