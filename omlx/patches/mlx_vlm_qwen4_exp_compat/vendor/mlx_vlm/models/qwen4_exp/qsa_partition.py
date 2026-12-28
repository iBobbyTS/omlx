# SPDX-License-Identifier: Apache-2.0
"""QSA selection as either MLX partition masks or ascending block indices."""

import mlx.core as mx

from . import qsa_reduction
from .qsa_fast import _DECODE_SDPA_PASS1_SOURCE

# Score and radix cutoff adapted from jundot/omlx #7061, 88c716d2. Use one
# mask word per 32 positions of four adjacent MLX attention partitions.

_SCORE = r"""
    const uint block = thread_position_in_grid.x, row = thread_position_in_grid.y;
    const device vec<T, 4>* key = (const device vec<T, 4>*)(pooled + (size_t)block * DIM);
    float score = 0;
    for (uint h = 0; h < HEADS; h++) {
        const device vec<T, 4>* query =
            (const device vec<T, 4>*)(queries + ((size_t)h * queries_shape[2] + row) * DIM);
        float sum = 0;
        for (uint i = 0; i < DIM / 4; i++) sum += dot(float4(query[i]), float4(key[i]));
        score += max(sum, 0.0f);
    }
    scores[(size_t)row * scores_width[0] + block] = score;
"""

_CUTOFF = r"""
    constexpr uint BINS = 2048, GROUPS = THREADS / 32, OWNED = BINS / THREADS;
    const uint row = threadgroup_position_in_grid.y;
    const uint thread_id = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup, group = simdgroup_index_in_threadgroup;
    const uint width = scores_shape[1];
    const uint blocks = min(width, (uint(first_seen[0]) + row) / RATIO);
    const uint chunk = (blocks + THREADS - 1) / THREADS * 32;
    const uint begin = group * chunk + lane, end = min(blocks, (group + 1) * chunk);
    const device uint* bits = (const device uint*)scores + (size_t)row * width;
    const auto key = [&](uint i) { return bits[i] & 0x7fffffffu; };
    threadgroup atomic_uint bins[BINS];
    threadgroup uint sums[GROUPS + 2];
    uint prefix = 0, wanted = TOPK;
    for (int shift = 20; shift >= -2; shift -= 11) {
        const uint low = uint(max(shift, 0)), digits = shift < 0 ? 9 : 11;
        for (uint i = thread_id; i < BINS; i += THREADS)
            atomic_store_explicit(&bins[i], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = begin; i < end; i += 32)
            if (shift == 20 || key(i) >> (low + digits) == prefix)
                atomic_fetch_add_explicit(
                    &bins[key(i) >> low & ((1u << digits) - 1)], 1, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint counts[OWNED], owned = 0;
        for (uint i = 0; i < OWNED; i++) {
            counts[i] = atomic_load_explicit(
                &bins[BINS - 1 - thread_id * OWNED - i], memory_order_relaxed);
            owned += counts[i];
        }
        const uint total = simd_sum(owned);
        if (lane == 0) sums[group] = total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint above = simd_prefix_exclusive_sum(owned);
        for (uint i = 0; i < group; i++) above += sums[i];
        if (above < wanted && wanted <= above + owned)
            for (uint i = 0; i < OWNED; i++) {
                if (above + counts[i] >= wanted) {
                    sums[GROUPS] = prefix << digits | (BINS - 1 - thread_id * OWNED - i);
                    sums[GROUPS + 1] = wanted - above;
                    break;
                }
                above += counts[i];
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = sums[GROUPS];
        wanted = sums[GROUPS + 1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint higher = 0, ties = 0;
    for (uint i = begin; i < end; i += 32) {
        higher += key(i) > prefix;
        ties += key(i) == prefix;
    }
    const uint group_higher = simd_sum(higher), group_ties = simd_sum(ties);
    if (lane == 0) {
        sums[group] = group_higher;
        atomic_store_explicit(&bins[group], group_ties, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint skipped = 0;
    for (uint i = 0; i < GROUPS; i++)
        skipped += atomic_load_explicit(&bins[i], memory_order_relaxed);
    skipped -= wanted;
"""

_SELECT = (
    _CUTOFF
    + r"""
    constexpr uint P = PARTS / RATIO;
    threadgroup atomic_uint selected[P * WORDS];
    for (uint i = thread_id; i < P * WORDS; i += THREADS)
        atomic_store_explicit(&selected[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tie = 0;
    for (uint i = 0; i < group; i++)
        tie += atomic_load_explicit(&bins[i], memory_order_relaxed);
    for (uint i = begin - lane; i < end; i += 32) {
        const uint at = i + lane, value = at < end ? key(at) : 0;
        const uint tied = at < end && value == prefix;
        const uint tie_rank = tie + simd_prefix_exclusive_sum(tied);
        const uint hit = at < end && (value > prefix || (tied && tie_rank >= skipped));
        if (hit) {
            const uint step = at / P;
            atomic_fetch_or_explicit(&selected[(at % P) * WORDS + step / 32],
                                     1u << (step % 32), memory_order_relaxed);
        }
        tie += simd_sum(tied);
    }
    if (thread_id == 0 && (uint(first_seen[0]) + row) % RATIO != 0) {
        const uint step = blocks / P;
        atomic_fetch_or_explicit(&selected[(blocks % P) * WORDS + step / 32],
                                 1u << (step % 32), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = thread_id; i < P * WORDS; i += THREADS) {
        mask[row * P * WORDS + i] = atomic_load_explicit(&selected[i], memory_order_relaxed);
    }
"""
)

_INDICES = (
    _CUTOFF
    + r"""
    uint slot = 0, tie = 0;
    for (uint i = 0; i < group; i++) {
        slot += sums[i];
        tie += atomic_load_explicit(&bins[i], memory_order_relaxed);
    }
    slot += tie > skipped ? tie - skipped : 0;
    for (uint i = begin - lane; i < end; i += 32) {
        const uint at = i + lane, value = at < end ? key(at) : 0;
        const uint tied = at < end && value == prefix;
        const uint tie_rank = tie + simd_prefix_exclusive_sum(tied);
        const uint hit = at < end && (value > prefix || (tied && tie_rank >= skipped));
        const uint rank = slot + simd_prefix_exclusive_sum(hit);
        if (hit) selected[(size_t)row * TOPK + rank] = at;
        slot += simd_sum(hit);
        tie += simd_sum(tied);
    }
"""
)

_indices = mx.fast.metal_kernel(
    name="qwen4_chronological_blocks",
    input_names=["scores", "first_seen"],
    output_names=["selected"],
    source=_INDICES,
)
_score = mx.fast.metal_kernel(
    name="qwen4_partition_scores",
    input_names=["queries", "pooled", "scores_width"],
    output_names=["scores"],
    source=_SCORE,
)
_select = mx.fast.metal_kernel(
    name="qwen4_partition_mask",
    input_names=["scores", "first_seen"],
    output_names=["mask"],
    source=_SELECT,
)
_first = mx.fast.metal_kernel(
    name="qwen4_partition_values",
    input_names=["queries", "keys", "values", "mask", "scale"],
    output_names=["partials", "sums", "maxs"],
    source="#define QSA_PACKED_MASK 1\n" + _DECODE_SDPA_PASS1_SOURCE,
    ensure_row_contiguous=False,
)
_second = mx.fast.metal_kernel(
    name="qwen4_partition_combine",
    input_names=["partials", "sums", "maxs"],
    output_names=["out"],
    source="#define REDUCE_IN_SIMD 1\n" + qsa_reduction.COMBINE,
)


def partitions(past: int, rows: int) -> int | None:
    """Use a single MLX partition count only within one launch range."""
    end = past + rows
    if not 1 <= rows <= 16 or past < 2051:
        return None
    for start, stop, width in (
        (2051, 8192, 128),
        (8192, 32768, 256),
        (32768, 65536, 512),
        (65536, 131072, 1024),
    ):
        if past >= start and end <= stop:
            return width
    return None


def _scores(queries, pooled, past):
    _, heads, rows, dim = queries.shape
    width = (past + rows) // 4
    dtype = queries.dtype
    return _score(
        inputs=[queries, pooled, mx.array([width], dtype=mx.uint32)],
        template=[("T", dtype), ("HEADS", heads), ("DIM", dim)],
        grid=(width, rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows, width)],
        output_dtypes=[mx.float32],
    )[0]


def select_blocks(queries, pooled, past):
    """Emit the best 512 complete blocks in chronological order, per row."""
    rows = queries.shape[2]
    return _indices(
        inputs=[_scores(queries, pooled, past), mx.array([past + 1], dtype=mx.uint32)],
        template=[("TOPK", 512), ("RATIO", 4), ("THREADS", 512)],
        grid=(512, rows, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[(rows, 512)],
        output_dtypes=[mx.uint32],
    )[0]


def expanded_mask(queries, pooled, past, parts):
    """Unpack a common selection when rows straddle two SDPA launch ranges."""
    end = past + queries.shape[2]
    words = packed_mask(queries, pooled, past, parts)
    ids = mx.arange(end, dtype=mx.uint32)
    bits = words[:, (ids % parts) // 4, ids // parts // 32]
    selected = (bits >> (ids // parts % 32)) & 1
    ends = past + 1 + mx.arange(queries.shape[2], dtype=mx.uint32)
    return (selected.astype(mx.bool_) & (ids[None] < ends[:, None]))[None, None]


def packed_mask(queries, pooled, past, parts):
    """Pack the selected blocks of each causal row by residue modulo parts / 4."""
    rows = queries.shape[2]
    words = 2 if parts == 128 else 4
    return _select(
        inputs=[_scores(queries, pooled, past), mx.array([past + 1], dtype=mx.uint32)],
        template=[
            ("TOPK", 512),
            ("RATIO", 4),
            ("THREADS", 512),
            ("PARTS", parts),
            ("WORDS", words),
        ],
        grid=(512, rows, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[(rows, parts // 4, words)],
        output_dtypes=[mx.uint32],
    )[0]


def attend(q, k, v, mask, scale, blocks):
    """Compute each verify row with the accumulation order of one-token SDPA."""
    _, heads, rows, dim = q.shape
    heads_per_simd = 2
    groups = heads // k.shape[1] // heads_per_simd
    parts, sums, maxs = _first(
        inputs=[q, k, v, mask, mx.array([scale], dtype=mx.float32)],
        template=[
            ("T", q.dtype),
            ("D", dim),
            ("V", dim),
            ("BLOCKS", blocks),
            ("WORDS", mask.shape[2]),
            ("HPT", heads_per_simd),
        ],
        grid=(32 * k.shape[1], groups, blocks * rows),
        threadgroup=(32, groups, 1),
        output_shapes=[
            (heads * rows, blocks, dim),
            (heads * rows, blocks),
            (heads * rows, blocks),
        ],
        output_dtypes=[q.dtype, mx.float32, mx.float32],
    )
    return _second(
        inputs=[parts, sums, maxs],
        template=[("T", q.dtype), ("D", dim), ("BLOCKS", blocks)],
        grid=(heads * rows * 1024, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(1, heads, rows, dim)],
        output_dtypes=[q.dtype],
    )[0]
