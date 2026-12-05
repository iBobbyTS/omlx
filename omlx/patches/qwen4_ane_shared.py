# SPDX-License-Identifier: Apache-2.0
"""Opt-in replacement for a Qwen4 shared expert in ordinary prefill."""

import logging
import os
from contextlib import nullcontext
from threading import Lock
from dataclasses import dataclass
from functools import wraps
from typing import Any

import mlx.core as mx

from ..custom_kernels.quant_matmul import ane
from .qwen35_ane_prefill import _affine_spec

logger = logging.getLogger(__name__)


@dataclass
class SharedProjection:
    model: Any
    tile: int
    layer_index: int
    called: bool = False
    bank_lock: Any = None


def _install_shared_dispatch(cls):
    if "_omlx_qwen4_ane_shared_dispatch" in cls.__dict__:
        return
    original = cls.__call__

    @wraps(original)
    def call(module, inputs, *args, **kwargs):
        state = getattr(module, "_omlx_ane_prefill_state", None)
        if not (
            isinstance(state, SharedProjection)
            and inputs.ndim == 3
            and inputs.shape[:2] == (1, state.tile)
            and inputs.dtype in (mx.bfloat16, mx.float16)
            and not (args and args[0])
            and not kwargs.get("target_verify", False)
        ):
            return original(module, inputs, *args, **kwargs)

        packed = mx.contiguous(inputs[0].astype(mx.float16).T)
        mx.eval(packed)
        try:
            with state.bank_lock if state.bank_lock is not None else nullcontext():
                output = ane._ext.ane_planar(packed, state.model)
                mx.eval(output)
        except RuntimeError:
            if not state.model.has_error():
                raise
            module._omlx_ane_prefill_state = None
            logger.warning("Qwen4 ANE shared expert failed at layer %d", state.layer_index, exc_info=True)
            return original(module, inputs, *args, **kwargs)
        if not state.called:
            state.called = True
            logger.info("Qwen4 ANE shared expert executed at layer %d, tile %d", state.layer_index, state.tile)
        return output.T[None].astype(inputs.dtype)

    cls.__call__ = call
    cls._omlx_qwen4_ane_shared_dispatch = True


def _dequantize_shared(expert):
    projections = tuple(getattr(expert, f"{name}_proj", None) for name in ("gate", "up", "down"))
    specs = [
        _affine_spec(linear, getattr(getattr(linear, "scales", None), "dtype", None))
        for linear in projections
    ]
    if any(spec is None for spec in specs):
        return None
    weights = [
        mx.contiguous(mx.dequantize(
            linear.weight, linear.scales, linear.biases, dtype=mx.float32,
            bits=bits, group_size=group,
        ))
        for linear, (bits, group) in zip(projections, specs)
    ]
    mx.eval(weights)
    return weights


def configure_qwen4_ane_shared(model):
    limit = int(os.environ.get("OMLX_QWEN4_ANE_SHARED_LAYERS", "1"))
    tile = int(os.environ.get("OMLX_QWEN4_ANE_SHARED_TILE", "4096"))
    use_bank = os.environ.get("OMLX_QWEN4_ANE_BANK") == "1"
    maximum = 12 if use_bank else 4
    if not 1 <= limit <= maximum or tile < 32 or tile % 32:
        raise ValueError(f"Qwen4 ANE shared expert needs 1–{maximum} layers and a positive 32-aligned tile")
    if not ane.is_native_available() or not ane._ext.ane_available():
        logger.warning("Qwen4 ANE shared expert native runtime is unavailable")
        return

    bank = ane.ane_fused_bank_builder(tile) if use_bank else None
    pending = []
    count = 0
    for index, layer in enumerate(model.language_model.model.layers):
        shared = getattr(layer.mlp, "shared_expert", None)
        if shared is None:
            continue
        try:
            weights = _dequantize_shared(shared)
            if weights is None:
                continue
            if bank is not None:
                bank.add(*weights)
                pending.append((shared, index))
            else:
                program = ane._ext.ane_compile_swiglu_down(*weights, tile, 0)
                _install_shared_dispatch(type(shared))
                shared._omlx_ane_prefill_state = SharedProjection(program, tile, index)
        except RuntimeError:
            logger.warning("Qwen4 ANE shared expert layer %d failed to compile", index, exc_info=True)
            continue
        count += 1
        if count == limit:
            break
    if pending:
        try:
            programs = bank.compile(0, 0, len(pending))
        except RuntimeError:
            logger.warning("Qwen4 ANE shared expert procedure bank failed to compile", exc_info=True)
            count = 0
        else:
            lock = Lock()
            for (shared, index), program in zip(pending, programs, strict=True):
                _install_shared_dispatch(type(shared))
                shared._omlx_ane_prefill_state = SharedProjection(program, tile, index, bank_lock=lock)
    model._omlx_ane_mlp_prefill_count = count
    model._omlx_ane_resident_program_count = count
    logger.info("Qwen4 ANE shared expert compiled %d layers for tile %d (bank=%s)", count, tile, use_bank)
