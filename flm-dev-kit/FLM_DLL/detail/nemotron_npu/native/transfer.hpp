// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
// All Nano MM widths and row strides are multiples of 32. VCVTNEPS2BF16
// matches the FLM type's ties-to-even and denormals-to-signed-zero rules.
#pragma once
#include <algorithm>
#include <immintrin.h>
#include <cstring>

namespace nano::prefill {
template <class BF>
inline void pack(BF *dst, const float *src, int n, int cols, int stride, int capacity) {
    static_assert(sizeof(BF) == 2);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < capacity; ++i) {
        auto row = dst + i * stride;
        int valid = i < n ? cols : 0;
        for (int j = 0; j < valid; j += 32) {
            auto low = _mm512_loadu_ps(src + i * cols + j);
            auto high = _mm512_loadu_ps(src + i * cols + j + 16);
            auto data = _mm512_cvtne2ps_pbh(high, low);
            std::memcpy(static_cast<void *>(row + j), &data, sizeof(data));
        }
        // Clear all unused columns and rows, including a short last chunk.
        std::fill(row + valid, row + stride, BF(0.f));
    }
}

template <class BF> inline void unpack(float *dst, const BF *src, int n, int cols, int stride) {
    static_assert(sizeof(BF) == 2);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < cols; j += 16) {
            decltype(_mm512_cvtneps_pbh(_mm512_setzero_ps())) chunk;
            static_assert(sizeof(chunk) == 16 * sizeof(BF));
            std::memcpy(&chunk, src + i * stride + j, sizeof(chunk));
            _mm512_storeu_ps(dst + i * cols + j, _mm512_cvtpbh_ps(chunk));
        }
}
} // namespace nano::prefill
