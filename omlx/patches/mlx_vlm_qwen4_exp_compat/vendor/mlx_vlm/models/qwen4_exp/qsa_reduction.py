# SPDX-License-Identifier: Apache-2.0
"""Shared second pass for Qwen4 vector attention, with an optional sigmoid gate."""

COMBINE = r"""
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int elem_per_thread = D / BD;
    typedef float U;

    thread U o[elem_per_thread] = {0};
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
#ifdef APPLY_GATE
    const size_t q_offset = (size_t)threadgroup_position_in_grid.y * threadgroups_per_grid.x
        + threadgroup_position_in_grid.x;
#else
    const size_t q_offset = threadgroup_position_in_grid.x;
#endif
#ifdef REDUCE_IN_SIMD
    // One SIMD group reduces eight channels. Partition j is still summed by lane j.
    const uint part = simd_lid, channel = simd_gid;
#else
    threadgroup U outputs[BN * BD];
    const uint part = simd_gid, channel = simd_lid;
#endif
    const device T* pp = partials + q_offset * BLOCKS * D + part * D
        + channel * elem_per_thread;
    const device float* sp = sums + q_offset * BLOCKS;
    const device float* mp = maxs + q_offset * BLOCKS;

    U sum_exp_score = 0.0;
    U max_score = Limits<U>::finite_min;

    for (int b = 0; b < BLOCKS / BN; ++b) {
        max_score = max(max_score, mp[simd_lid + BN * b]);
    }
    max_score = simd_max(max_score);

    for (int b = 0; b < BLOCKS / BN; ++b) {
        U factor = fast::exp(mp[simd_lid + BN * b] - max_score);
        sum_exp_score += factor * sp[simd_lid + BN * b];
    }
    sum_exp_score = simd_sum(sum_exp_score);

    for (int b = 0; b < BLOCKS / BN; ++b) {
        U factor = fast::exp(mp[part] - max_score);
        for (int i = 0; i < elem_per_thread; i++) {
            o[i] += factor * static_cast<U>(pp[i]);
        }
        mp += BN;
        sp += BN;
        pp += BN * D;
    }

    for (int i = 0; i < elem_per_thread; i++) {
#ifdef REDUCE_IN_SIMD
        o[i] = simd_sum(o[i]);
        o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
#else
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
        o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    }

    if (simd_lid == 0) {
        for (int i = 0; i < elem_per_thread; i++) {
            const size_t index = q_offset * D + simd_gid * elem_per_thread + i;
#ifdef APPLY_GATE
            out[index] = static_cast<T>(o[i]) * gate[index];
#else
            out[index] = static_cast<T>(o[i]);
#endif
        }
    }
"""
