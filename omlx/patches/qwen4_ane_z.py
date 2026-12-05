# SPDX-License-Identifier: Apache-2.0
"""Experimental Qwen4 GDN prefill z projection on a single ANE."""

import logging
import os
from contextlib import nullcontext
from threading import Lock
from dataclasses import dataclass
from typing import Any

import mlx.core as mx

from ..custom_kernels.quant_matmul import ane
from .qwen35_ane_prefill import _affine_spec

logger = logging.getLogger(__name__)


@dataclass
class ZProjection:
    model: Any
    sequence_length: int
    layer_index: int
    overlap: bool
    calls: int = 0
    bank_lock: Any = None


def configure_qwen4_ane_z(model) -> int:
    mode = os.environ.get("OMLX_QWEN4_ANE_Z", "off")
    if mode not in {"serial", "overlap"}:
        return 0
    layer_limit = int(os.environ.get("OMLX_QWEN4_ANE_Z_LAYERS", "1"))
    tile = int(os.environ.get("OMLX_QWEN4_ANE_Z_TILE", "2048"))
    use_bank = os.environ.get("OMLX_QWEN4_ANE_BANK") == "1"
    maximum = 24 if use_bank else 4
    if not 1 <= layer_limit <= maximum or tile < 32 or tile % 32:
        raise ValueError(f"Qwen4 ANE z needs 1–{maximum} layers and a positive 32-aligned tile")
    native = ane._ext
    if not ane.is_native_available() or not native.ane_available():
        logger.warning("Qwen4 ANE z native runtime is unavailable")
        return 0

    bank = ane.ane_linear_bank_builder(tile) if use_bank else None
    pending = []
    count = 0
    for index, layer in enumerate(model.language_model.model.layers):
        module = getattr(layer, "linear_attn", None)
        if module is None or getattr(layer, "ple", None) is not None:
            continue
        linear = module.in_proj_z
        scales = getattr(linear, "scales", None)
        spec = _affine_spec(linear, getattr(scales, "dtype", None))
        if spec is None:
            continue
        bits, group = spec
        try:
            weight = mx.contiguous(mx.dequantize(
                linear.weight, linear.scales, linear.biases,
                group_size=group, bits=bits, dtype=mx.float32,
            ))
            mx.eval(weight)
            if bank is not None:
                bank.add(weight)
                pending.append((module, index))
            else:
                program = native.ane_compile_linear(weight, tile, 0)
                module._omlx_ane_gdn_state = ZProjection(program, tile, index, mode == "overlap")
        except RuntimeError:
            logger.warning("Qwen4 ANE z layer %d failed to compile", index, exc_info=True)
            continue
        count += 1
        if count == layer_limit:
            break
    if pending:
        try:
            programs = bank.compile(0, 0, len(pending))
        except RuntimeError:
            logger.warning("Qwen4 ANE z procedure bank failed to compile", exc_info=True)
            count = 0
        else:
            lock = Lock()
            for (module, index), program in zip(pending, programs, strict=True):
                module._omlx_ane_gdn_state = ZProjection(
                    program, tile, index, mode == "overlap", bank_lock=lock,
                )
    model._omlx_ane_mlp_prefill_count = 0
    model._omlx_ane_gdn_prefill_count = count
    model._omlx_ane_resident_program_count = count
    logger.info("Qwen4 ANE z compiled %d layers for tile %d (%s, bank=%s)", count, tile, mode, use_bank)
    return count


def project_qwen4_ane_z(module, inputs, mixed_qkv, b, a):
    state = getattr(module, "_omlx_ane_gdn_state", None)
    if not isinstance(state, ZProjection) or inputs.shape[1] != state.sequence_length:
        return module.in_proj_z(inputs)

    packed = mx.contiguous(inputs[0].astype(mx.float16).T)
    mx.eval(packed)
    if state.overlap:
        mx.async_eval(mixed_qkv, b, a)
    try:
        # The bank's procedures can alias one pair of IOSurfaces. Hold the
        # lock through the output copy, not just the ANE evaluate call.
        with state.bank_lock if state.bank_lock is not None else nullcontext():
            output = ane._ext.ane_planar(packed, state.model)
            mx.eval(output)
    except RuntimeError:
        if not state.model.has_error():
            raise
        module._omlx_ane_gdn_state = None
        logger.warning("Qwen4 ANE z failed at layer %d; using GPU", state.layer_index, exc_info=True)
        return module.in_proj_z(inputs)
    state.calls += 1
    if state.calls == 1:
        logger.info("Qwen4 ANE z executed at layer %d, tile %d", state.layer_index, state.sequence_length)
    return output.T[None].astype(inputs.dtype)
