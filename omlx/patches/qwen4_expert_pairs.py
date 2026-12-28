# SPDX-License-Identifier: Apache-2.0
"""Share quantized rows between two matching expert slots in one verify window."""

# Supported formats have no tail in the input dimension. Both dots use
# the original qdot_n ordering and independently round their gated values.
PAIR_ROWS = r"""
template <typename T, int K, int NR>
METAL_FUNC void qmv_pair(
    const device uint8_t* wa, const device T* sa, const device T* ba, size_t ra,
    const device uint8_t* wb, const device T* sb, const device T* bb, size_t rb,
    const device T* x0, const device T* x1,
    uint lane, thread float* result, thread float* next) {
    constexpr int W = K * BYTES_PER_PACK / PACK_FACTOR;
    constexpr int G = K / GS;
    const int lane_w = int(lane) * PACKS_PER_THREAD * BYTES_PER_PACK;
    const int lane_g = int(lane) / SCALE_STEP_PER_THREAD;
    wa += ra * W + lane_w;
    wb += rb * W + lane_w;
    sa += ra * G + lane_g;
    sb += rb * G + lane_g;
    ba += ra * G + lane_g;
    bb += rb * G + lane_g;
    x0 += int(lane) * VALUES_PER_THREAD;
    x1 += int(lane) * VALUES_PER_THREAD;
    float vec0[VALUES_PER_THREAD], vec1[VALUES_PER_THREAD];
    for (int j = 0; j < NR * 2; j++) {
        result[j] = 0;
        next[j] = 0;
    }
    for (int k = 0; k < K; k += BLOCK_SIZE) {
        float sum0 = load_vector<T>(x0 + k, vec0);
        float sum1 = load_vector<T>(x1 + k, vec1);
        for (int j = 0; j < NR * 2; j++) {
            const bool a = j < NR;
            const int r = a ? j : j - NR;
            const device uint8_t* wl = (a ? wa : wb) + r * W + k * BYTES_PER_PACK / PACK_FACTOR;
            float s = (a ? sa : sb)[r * G + k / GS];
            float b = (a ? ba : bb)[r * G + k / GS];
            result[j] += qdot_n(wl, vec0, s, b, sum0, VALUES_PER_THREAD);
            next[j] += qdot_n(wl, vec1, s, b, sum1, VALUES_PER_THREAD);
        }
    }
    for (int j = 0; j < NR * 2; j++) {
        result[j] = simd_sum(result[j]);
        next[j] = simd_sum(next[j]);
    }
}
"""

SHARED = r"""
      if (window_row & 1) return;
      if (window_row + 1 < M) {
        float next[2 * RPS];
        st::qmv_pair<T, K, RPS>(
          (const device uint8_t*)sg_w, sg_s, sg_b, out_row,
          (const device uint8_t*)su_w, su_s, su_b, out_row,
          x, x + K, simd_lid, result, next);
        swiglu_store<T, RPS>(result, y + TOPK * NI + out_row, simd_lid);
        swiglu_store<T, RPS>(next, y + (TOPK * NI + NS + 1) + TOPK * NI + out_row, simd_lid);
        return;
      }
"""

# Scan 32 slots per ballot. For each expert, successive even/odd
# occurrences form pairs and both outputs keep their original slot.
ROUTED = r"""
    constexpr int LANES = 32;
    const int offset = window_row * TOPK;
    const int pos = offset + slot;
    const uint bit = 1u << (pos % LANES);
    uint rank = 0;
    int partner = M * TOPK;
    for (int first = 0; first < M * TOPK; first += LANES) {
        const int member = first + int(simd_lid);
        const bool match = member < M * TOPK && size_t(rhs[member - offset]) == expert;
        const uint mask = simd_sum(match ? (1u << simd_lid) : 0u);
        if (first + LANES <= pos) {
            rank += popcount(mask);
        } else {
            const bool current = first <= pos;
            if (current) rank += popcount(mask & (bit - 1));
            const uint higher = current ? mask & ~(bit | (bit - 1)) : mask;
            if (higher) partner = min(partner, first + int(ctz(higher)));
        }
    }
    if (rank & 1) return;
    if (partner < M * TOPK) {
        const int dist = partner / TOPK - window_row;
        const int other_slot = partner % TOPK;
        float next[2 * RPS];
        rt::qmv_pair<T, K, RPS>(
           (const device uint8_t*)w, scales, biases, expert * (2 * NI) + out_row,
           (const device uint8_t*)w, scales, biases, expert * (2 * NI) + NI + out_row,
           x, x + dist * K, simd_lid, result, next);
        swiglu_store<T, RPS>(result, y + slot * NI + out_row, simd_lid);
        swiglu_store<T, RPS>(next, y + dist * (TOPK * NI + NS + 1) + other_slot * NI + out_row, simd_lid);
        return;
    }
"""
