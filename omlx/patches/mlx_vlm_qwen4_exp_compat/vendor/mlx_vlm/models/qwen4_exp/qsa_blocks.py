# SPDX-License-Identifier: Apache-2.0
# Adapted from jundot/omlx PR 7061, 88c716d258859e44ccdf923b266c8572f6b35af9.
# Local changes use singleton launches and bound reads at a partial final block.
"""M4 Max attention over chronologically sorted four-token blocks.

Prefill has one SIMD group per query row and KV head. Decode uses 32
groups per row, with independent row positions so a rejected suffix can
be trimmed without changing the accepted tokens.
"""

from __future__ import annotations

import mlx.core as mx

from omlx.custom_kernels.fragments import HEADER, LANE

RATIO = 4
_HEADS = 8
_KV_HEADS = 2
_DIM = 256
_DECODE_SPLITS = 32
_ATTEND = (
    LANE
    + """
    constexpr int STEP = 2 * FRAGMENTS, STEPS = TOPK / STEP + 1;
    constexpr int STEPS_A_SPLIT = (STEPS + SPLITS - 1) / SPLITS;
    const int split = threadgroup_position_in_grid.x;
    const int row = threadgroup_position_in_grid.y, kv = threadgroup_position_in_grid.z;
    const int seen = first_seen[0] + row, complete = seen / RATIO, tail = seen % RATIO;
    const int blocks = min(TOPK, complete), slots = blocks + (tail > 0);
    const device uint* list = selected + (size_t)row * TOPK;
    const device ushort* query = (const device ushort*)queries
        + (size_t)(8 * kv + r) * queries_strides[1] + (size_t)row * queries_strides[2] + 64 * c;
    const device ushort* key = (const device ushort*)keys + (size_t)kv * keys_strides[1] + 32 * r;
    const device ushort* value =
        (const device ushort*)values + (size_t)kv * values_strides[1] + 64 * c;
    vec<W, 2> q[32];
    float2 o[32];
    UNROLL for (int f = 0; f < 32; f++) {
        q[f] = pair<T, W>(uint(query[f]) | uint(query[32 + f]) << 16);
        o[f] = 0;
    }
    float top = -INFINITY, sum = 0;
    const int stop = min(slots, (split + 1) * STEPS_A_SPLIT * STEP);
    for (int at = split * STEPS_A_SPLIT * STEP; at < stop; at += STEP) {
        float2 s[FRAGMENTS];
        float best = -INFINITY;
        UNROLL for (int g = 0; g < FRAGMENTS; g++) {
            const int slot = at + 2 * g + (c >> 1);
            const int block = slot < blocks ? int(list[slot]) : slot < slots ? complete : 0;
            const int2 token = 2 * (c & 1) + int2(0, 1);
            const size_t first = min(block * RATIO + token.x, seen - 1);
            const size_t second = min(block * RATIO + token.y, seen - 1);
            const device uint4* k = (const device uint4*)(key + first * keys_strides[2]);
            const device uint4* other = (const device uint4*)(key + second * keys_strides[2]);
            s[g] = 0;
            UNROLL for (int i = 0; i < 4; i++) {
                const uint4 even = k[i], odd = other[i];
                UNROLL for (int j = 0; j < 4; j++) {
                    const vec<W, 2> x = pair<T, W>(even[j]), y = pair<T, W>(odd[j]);
                    mma<W, W>(s[g], q[8 * i + 2 * j], vec<W, 2>(x.x, y.x));
                    mma<W, W>(s[g], q[8 * i + 2 * j + 1], vec<W, 2>(x.y, y.y));
                }
            }
            const bool2 visible = bool2(slot < blocks) || (bool2(slot < slots) && token < tail);
            s[g] = select(float2(-INFINITY), s[g] * scale[0], visible);
            best = max(best, max(s[g].x, s[g].y));
        }
        best = max(best, simd_shuffle_xor(best, 1));
        best = max(top, max(best, simd_shuffle_xor(best, 8)));
        const float decay = fast::exp(top - best);
        top = best;
        float part = 0;
        UNROLL for (int g = 0; g < FRAGMENTS; g++) {
            s[g] = fast::exp(s[g] - top);
            part += s[g].x + s[g].y;
        }
        part += simd_shuffle_xor(part, 1);
        sum = sum * decay + part + simd_shuffle_xor(part, 8);
        UNROLL for (int f = 0; f < 32; f++) o[f] *= decay;
        UNROLL for (int g = 0; g < FRAGMENTS; g++) {
            const int slot = at + 2 * g + (r >> 2);
            const int block = slot < blocks ? int(list[slot]) : slot < slots ? complete : 0;
            const int token = min(block * RATIO + (r & 3), seen - 1);
            const device uint4* v = (const device uint4*)(value + (size_t)token * values_strides[2]);
            UNROLL for (int i = 0; i < 8; i++) {
                const uint4 word = v[i];
                UNROLL for (int j = 0; j < 4; j++)
                    mma<float, W>(o[4 * i + j], s[g], ranged<T, W>(word[j]));
            }
        }
    }
"""
)

_STORE_ROW = """
    device T* out = output + ((size_t)row * HEADS * KV_HEADS + 8 * kv + r) * 256 + 64 * c;
    UNROLL for (int f = 0; f < 32; f++) {
        const float2 x = o[f] / sum * RANGE<T, W>;
        out[2 * f] = T(x.x);
        out[2 * f + 1] = T(x.y);
    }
"""

_STORE_SPLIT = """
    const size_t part = (((size_t)row * KV_HEADS + kv) * SPLITS + split) * 8 + r;
    device float* out = parts + part * 256 + 64 * c;
    UNROLL for (int f = 0; f < 32; f++) {
        out[2 * f] = o[f].x * RANGE<T, W>;
        out[2 * f + 1] = o[f].y * RANGE<T, W>;
    }
    if (c == 0) {
        tops[2 * part] = top;
        tops[2 * part + 1] = sum;
    }
"""

_COMBINE = """
    const uint d = thread_position_in_grid.x, row = thread_position_in_grid.y;
    const uint head = thread_position_in_grid.z;
    const size_t part = ((size_t)row * KV_HEADS + head / 8) * SPLITS * 8 + head % 8;
    float top = -INFINITY, sum = 0, total = 0;
    for (uint i = 0; i < SPLITS; i++) top = max(top, tops[2 * (part + 8 * i)]);
    for (uint i = 0; i < SPLITS; i++) {
        const size_t at = part + 8 * i;
        const float weight = fast::exp(tops[2 * at] - top);
        sum += weight * tops[2 * at + 1];
        total += weight * parts[at * 256 + d];
    }
    output[((size_t)row * HEADS * KV_HEADS + head) * 256 + d] = T(total / sum);
"""


def _kernel(name, inputs, outputs, source, header="", contiguous=True):
    return mx.fast.metal_kernel(
        name=f"omlx_qwen4_qsa_rows_{name}",
        input_names=inputs,
        output_names=outputs,
        source=source,
        header=header,
        ensure_row_contiguous=contiguous,
    )


_ATTEND_INPUTS = ["queries", "keys", "values", "selected", "first_seen", "scale"]
_attend = _kernel(
    "attend",
    _ATTEND_INPUTS,
    ["output"],
    _ATTEND + _STORE_ROW,
    HEADER,
)
_attend_split = _kernel(
    "attend_split",
    _ATTEND_INPUTS,
    ["parts", "tops"],
    _ATTEND + _STORE_SPLIT,
    HEADER,
    contiguous=False,
)
_combine = _kernel("combine", ["parts", "tops"], ["output"], _COMBINE)


def attend_blocks(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    selected: mx.array,
    past: int,
    scale: float,
    *,
    prompt: bool = False,
) -> mx.array:
    """[1, rows, heads, dim] of rows that attend ``selected`` and their open block.

    ``prompt`` keeps a row in one simdgroup, for launches with many rows.
    """
    rows, topk = selected.shape
    dtype = queries.dtype
    splits = 1 if prompt else _DECODE_SPLITS
    template = [
        ("T", dtype),
        ("W", dtype),
        ("TOPK", topk),
        ("RATIO", RATIO),
        ("HEADS", _HEADS),
        ("KV_HEADS", _KV_HEADS),
        ("SPLITS", splits),
        ("FRAGMENTS", 4 if prompt else 2),
    ]
    launch = {
        "inputs": [
            queries,
            keys,
            values,
            selected,
            mx.array([past + 1], dtype=mx.int32),
            mx.array([scale], dtype=mx.float32),
        ],
        "template": template,
        "grid": (32 * splits, rows, _KV_HEADS),
        "threadgroup": (32, 1, 1),
    }
    shape = (1, rows, _HEADS * _KV_HEADS, _DIM)
    if prompt:
        return _attend(**launch, output_shapes=[shape], output_dtypes=[dtype])[0]
    parts, tops = _attend_split(
        **launch,
        output_shapes=[
            (rows, _KV_HEADS * splits, _HEADS, _DIM),
            (rows, _KV_HEADS * splits, _HEADS, 2),
        ],
        output_dtypes=[mx.float32, mx.float32],
    )
    return _combine(
        inputs=[parts, tops],
        template=[
            ("T", dtype),
            ("HEADS", _HEADS),
            ("KV_HEADS", _KV_HEADS),
            ("SPLITS", splits),
        ],
        grid=(_DIM, rows, _HEADS * _KV_HEADS),
        threadgroup=(_DIM, 1, 1),
        output_shapes=[shape],
        output_dtypes=[dtype],
    )[0]


def attend(queries, keys, values, selected, past):
    """Use the same block reader for a gathered, many-row prompt."""
    return attend_blocks(
        queries,
        keys,
        values,
        selected[0].astype(mx.uint32),
        past,
        _DIM**-0.5,
        prompt=True,
    )
