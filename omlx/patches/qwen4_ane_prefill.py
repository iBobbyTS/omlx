# SPDX-License-Identifier: Apache-2.0
"""Single-ANE FP16 prefill for Qwen4-35B-A3B with resident experts."""

import logging
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass

import mlx.core as mx

from ..custom_kernels.quant_matmul import ane
from ..utils.hardware import is_m4_max
from .moe_expert_offload import VerifyWorkspace, qwen4_mapped_geometry
from .qwen4_ane_shared import _dequantize_shared

logger = logging.getLogger(__name__)

OUTPUT_MIN_ROWS = 1280
QUERY_MIN_ROWS = 1024
PROFILE_CATEGORY = {"shared": 0, "vz": 1, "out": 2, "query": 3}


def uses_block_draft(settings):
    """Identify the external drafter without enabling the embedded MTP head."""
    return bool(
        getattr(settings, "dflash_enabled", False)
        and getattr(settings, "dflash_draft_model", None)
    )


def matches_text_layout(model, settings):
    """Check the lazy parameter roots before deferring the vision tower."""
    if getattr(settings, "mtp_enabled", False):
        return set(model) == {"vision_tower", "language_model", "mtp"}
    return uses_block_draft(settings) and set(model) == {"vision_tower", "language_model"}


def supports_pipeline(model, settings):
    """Match the Qwen4 fused shared and two-thirds GDN projection layout."""
    return (
        supports_mapped_decode(model, settings)
        and settings.qwen35_ane_prefill_max_layers > 0
        and settings.qwen35_ane_prefill_gdn_max_layers > 0
        and not settings.moe_expert_offload_enabled
        and settings.qwen35_ane_prefill_fused_down
        and settings.qwen35_ane_prefill_shared_fraction == 1
        and settings.qwen35_ane_prefill_gdn
        and settings.qwen35_ane_prefill_gdn_fraction >= 2 / 3
        and not settings.qwen35_ane_prefill_dual_ane
        and not settings.qwen35_ane_prefill_cpu_enabled
        and getattr(settings, "qwen35_moe_weighted_sum_enabled", True)
        and settings.qwen35_ane_prefill_sequence_length == 2048
    )


def supports_mapped_decode(model, settings):
    """Check the checkpoint and PLE geometry shared by all expert placements."""
    config = model.language_model.args
    return (
        (settings.mtp_enabled or uses_block_draft(settings))
        and settings.qwen4_ple_ssd_offload
        and qwen4_mapped_geometry(vars(config))
        and getattr(model.language_model.lm_head, "bits", None) == 6
        and getattr(
            model.language_model.model.layers[0].linear_attn.in_proj_z, "bits", None
        )
        == 8
    )


def expanded_projection(projection, x):
    """Run a full prefill tile with a temporary matrix in activation precision."""
    return x @ _weight(projection, x.dtype).T


def _weight(projection, dtype=mx.float32):
    return mx.dequantize(
        projection.weight,
        projection.scales,
        projection.biases,
        group_size=projection.group_size,
        bits=projection.bits,
        dtype=dtype,
    )


class _Bank:
    def __init__(self, modules, kind, tile, owner):
        self.modules = [weakref.ref(module) for module in modules]
        self.kind = kind
        self.tile = tile
        self.owner = weakref.ref(owner)
        self.programs = None
        self.pending = None

    def builder(self):
        if self.kind == "shared":
            bank = ane._ext.AneFusedBankBuilder(self.tile)
            for ref in self.modules:
                bank.add(*_dequantize_shared(ref().shared_expert))
        else:
            bank = ane._ext.AneLinearBankBuilder(self.tile, True)
            for ref in self.modules:
                module = ref()
                if self.kind == "vz":
                    weight = mx.concatenate(
                        [
                            _weight(module.in_proj_qkv)[2 * module.key_dim :],
                            _weight(module.in_proj_z),
                        ]
                    )
                else:
                    projection = (
                        module.q_proj if self.kind == "query" else module.out_proj
                    )
                    weight = _weight(projection)
                weight = mx.contiguous(weight)
                mx.eval(weight)
                bank.add(weight)
                del weight
        return bank

    def program(self, index):
        if self.programs is None:
            if self.pending is None:
                self.programs = self.builder().compile(0, 0, len(self.modules))
            else:
                self.programs = self.pending.result()
            owner = self.owner()
            owner._omlx_ane_resident_program_count += 1
            category = PROFILE_CATEGORY[self.kind]
            owner._omlx_qwen4_ane_layout["loaded"][category] += len(self.programs)
            logger.info(
                "Qwen4 loaded %s bank with %d procedures", self.kind, len(self.programs)
            )
        return self.programs[index]


class _PrefillPreparation:
    def __init__(self, minimum, tile, boundary, banks):
        self.minimum = minimum
        self.tile = tile
        self.boundary = boundary
        self.banks = tuple(banks)

    @contextmanager
    def start(self, hidden, attention=None, mask=None, cache=None, positions=None):
        rows = hidden.shape[1]
        eligible = (
            hidden.shape[0] == 1
            and self.minimum <= rows <= self.tile
            and hidden.dtype in (mx.float16, mx.bfloat16)
        )
        missing = [
            b for b in self.banks
            if eligible and b.programs is None
            and (b.kind != "out" or rows >= OUTPUT_MIN_ROWS)
            and (
                b.kind != "query"
                or (
                    rows >= QUERY_MIN_ROWS
                    and attention._gathered_text_prefill_eligible(
                        hidden, mask, cache, positions, None, False
                    )
                )
            )
        ]
        if not missing:
            yield None
            return
        # Keep all MLX reads on the model thread. Only native builders
        # holding private copies of the weights may cross this boundary.
        with ThreadPoolExecutor(max_workers=2) as pool:
            try:
                for b in missing:
                    builder = b.builder()
                    b.pending = pool.submit(builder.compile, 0, 0, len(b.modules))
                yield self.boundary
            finally:
                for b in missing:
                    b.pending = None


@dataclass
class _Procedure:
    bank: _Bank
    index: int
    weight_bytes: int


def _procedures(owner, modules, tile, count, kind, size):
    for start in range(0, len(modules), count):
        block = modules[start : start + count]
        bank = _Bank(block, kind, tile, owner)
        for index in range(len(block)):
            yield _Procedure(bank, index, size)


@dataclass
class Projections:
    model: _Procedure
    minimum: int
    model1: _Procedure | None = None

    def matches(self, x):
        return (
            x.shape[0] == 1
            and self.minimum <= x.shape[1] <= self.model.bank.tile
            and x.dtype in (mx.bfloat16, mx.float16)
        )

    def project(self, x, independent, *, output=False):
        procedure = self.model1 if output else self.model
        category = PROFILE_CATEGORY[procedure.bank.kind]
        program = procedure.bank.program(procedure.index)
        rows = x.shape[1]
        padding = program.sequence_length - rows
        source = mx.pad(x[0], [(0, padding), (0, 0)]) if padding else x[0]
        result = ane._ext.ane_parallel(source, program, independent, category)
        return result[None, :rows] if padding else result[None]

    def projects_output(self, rows):
        return rows >= max(self.minimum, OUTPUT_MIN_ROWS)

    def gdn_inputs(self, module, x):
        b, a = module._project_gates(x)
        qkv = module.in_proj_qkv
        end = 2 * module.key_dim
        qk = mx.quantized_matmul(
            x,
            qkv.weight[:end],
            qkv.scales[:end],
            qkv.biases[:end],
            transpose=True,
            group_size=qkv.group_size,
            bits=qkv.bits,
        )
        v, z = mx.split(self.project(x, [qk, b, a]), 2, axis=-1)
        return mx.concatenate([qk, v], axis=-1), z, b, a


def enable_pipeline(model, settings):
    """Reserve one shared program per group and load it on its first eligible call."""
    layers = model.language_model.model.layers
    tile = settings.qwen35_ane_prefill_sequence_length
    minimum = settings.qwen35_ane_prefill_tail_padding_min_tokens or tile
    boundary = max(0, len(layers) - settings.qwen35_ane_prefill_max_layers)
    for layer in layers[:boundary]:
        mixer = layer.linear_attn if layer.is_linear else layer.self_attn
        mixer._omlx_qwen4_expand_rows = tile
    layers = layers[boundary:]
    recurrent = [
        layer.linear_attn for layer in layers if layer.is_linear and "ple" not in layer
    ][: settings.qwen35_ane_prefill_gdn_max_layers]
    attention = [layer.self_attn for layer in layers if not layer.is_linear]
    blocks = [layer.mlp for layer in layers]
    vz = list(_procedures(model, recurrent, tile, 8, "vz", 2048 * 8192 * 2))
    down = list(_procedures(model, recurrent, tile, 12, "out", 4096 * 2048 * 2))
    queries = list(_procedures(model, attention, tile, 8, "query", 2048 * 8192 * 2))
    shared = list(_procedures(model, blocks, tile, 12, "shared", 3 * 2048 * 512 * 2))
    prepare_mapped_decode(model)
    for module, program, output in zip(recurrent, vz, down, strict=True):
        module._omlx_qwen4_ane = Projections(program, minimum, output)
    for module, program in zip(attention, queries, strict=True):
        module._omlx_qwen4_ane = Projections(program, max(minimum, QUERY_MIN_ROWS))
    for module, program in zip(blocks, shared, strict=True):
        module._omlx_qwen4_ane = Projections(program, minimum)

    group = {}
    for layer in layers:
        mixer = layer.linear_attn if layer.is_linear else layer.self_attn
        for module in (mixer, layer.mlp):
            pair = getattr(module, "_omlx_qwen4_ane", None)
            if pair is not None:
                group[pair.model.bank] = None
                if pair.model1 is not None:
                    group[pair.model1.bank] = None
    model.language_model.model._omlx_prefill_banks = _PrefillPreparation(
        minimum, tile, boundary, group
    )
    model._omlx_qwen4_ane_layout = {
        "minimum": minimum,
        "output_minimum": max(minimum, OUTPUT_MIN_ROWS),
        "query_minimum": max(minimum, QUERY_MIN_ROWS),
        "indexer_budget": model.language_model.args.indexer_budget,
        "query_layers": len(queries),
        "loaded": [0] * len(PROFILE_CATEGORY),
    }
    model._omlx_ane_mlp_prefill_count = len(shared)
    model._omlx_ane_gdn_prefill_count = len(vz)
    model._omlx_ane_resident_program_count = 0
    model._omlx_ane_tail_padding_min_tokens = (
        settings.qwen35_ane_prefill_tail_padding_min_tokens
    )
    logger.info(
        "Qwen4 FP16 ANE pipeline: %d V+z and output, %d shared, %d QSA, tile %d",
        len(vz),
        len(shared),
        len(queries),
        tile,
    )
    return len(shared)


def prepare_mapped_decode(model, expert_caches=()):
    """Prepare CPU row reads, the MTP vocabulary and short prompt reservations."""
    ple = model.language_model.model.layers[1].ple.ple_embedding
    ple.ngram_embedding.prepare_cpu(ple)
    model.language_model.model._omlx_ple_index = 1
    model.language_model._omlx_prompt_drafts = True
    if is_m4_max():
        model.language_model._omlx_mtp_sample_limit = 4
    model.language_model._omlx_prefill_persistent_suffix = True
    model.language_model._omlx_compact_qsa = True
    if expert_caches and all(getattr(c, "stacked", None) is not None for c in expert_caches):
        # Include the pending token. Every verified row retains all eight routes.
        top_k = model.language_model.args.num_experts_per_tok
        regions = {}
        for cache in expert_caches:
            cache.map_stacked_fields(regions)
        logger.info(
            "Mapped read-only expert layouts for %d layers across %d shards",
            len(expert_caches),
            len(regions),
        )
        slots = min(c.capacity for c in expert_caches)
        if slots == 8 and is_m4_max():
            model.language_model._omlx_expert_prefill_step = 4096
        if slots < top_k * 8:
            # Include the pending token when sizing the context-copy window.
            streamed = getattr(model.language_model, "_omlx_expert_prefill_step", None)
            slots = top_k * (16 if streamed else 8)
            work = VerifyWorkspace(expert_caches, slots)
            if streamed:
                work.share_all(expert_caches)
                logger.info("Shared-only verification for %d layers", len(expert_caches))
            logger.info("Transient verification workspace: %d slots", slots)
        model.language_model._omlx_copy_room = max(0, slots // top_k - 1)
