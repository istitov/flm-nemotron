// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
// Direct FP32 Q4_1 matvec on the same tiled weights as device_lt.cpp.
// Round activations to BF16 in the caller, including residual head inputs.
#include <cstddef>
#include <cstdint>
#include <immintrin.h>

namespace {
// Each byte holds the weights of an even row and its odd neighbor.
// Keep the two sets of rows apart until all columns have been summed.
inline __m512 even_bf16(__m512i p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(p, 16));
}

inline __m512 odd_bf16(__m512i p) {
    return _mm512_castsi512_ps(_mm512_and_si512(p, _mm512_set1_epi32(-65536)));
}

inline __m512i packed_column(const uint8_t *p) {
    const auto a = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p));
    const auto b = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p + 2048));
    return _mm512_cvtepu8_epi32(_mm_unpacklo_epi64(a, b));
}

inline void interleave(float *dst, __m512 even, __m512 odd) {
    const auto first = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    const auto last = _mm512_add_epi32(first, _mm512_set1_epi32(8));
    _mm512_storeu_ps(dst, _mm512_permutex2var_ps(even, first, odd));
    _mm512_storeu_ps(dst + 16, _mm512_permutex2var_ps(even, last, odd));
}
} // namespace

extern "C" int cpu_project(const uint8_t *w, size_t bytes, int m, int k, int n, const float *x,
                           float *y) {
    if (!w || !x || !y || m < 32 || m > 16384 || m % 32 || k < 32 || k > 12544 || k % 32 || n < 1 ||
        n > 256)
        return -1;
    const int tiles = (k + 255) / 256;
    if (bytes != size_t(m / 32) * tiles * 5120)
        return -2;
#pragma omp parallel for schedule(static)
    for (int row = 0; row < m; row += 32) {
        // Reuse each set of 32 decoded weights across up to 8 inputs.
        // Each output still accumulates columns in ascending order.
        auto block = [&]<int N>(int i) {
            __m512 lo[N] = {}, hi[N] = {};
            for (int col = 0; col < k; col += 32) {
                const auto block = w + ((row / 32) * tiles + col / 256) * 5120;
                const auto p = block + (col / 32 % 8) * 64;
                const auto q = block + 1024 + (col % 256) * 8;
                const auto scale = _mm512_loadu_si512(p);
                const auto bias = _mm512_loadu_si512(p + 512);
                const auto d0 = even_bf16(scale), d1 = odd_bf16(scale);
                const auto m0 = even_bf16(bias), m1 = odd_bf16(bias);
                for (int j = 0; j < 32; ++j) {
                    const auto packed = packed_column(q + 8 * j);
                    __m512 a, b;
                    if constexpr (N == 1) {
                        // VPERMPS uses the low four index bits for sixteen values.
                        const auto values = _mm512_setr_ps(0, 1, 2, 3, 4, 5, 6, 7,
                                                             8, 9, 10, 11, 12, 13, 14, 15);
                        a = _mm512_permutexvar_ps(packed, values);
                        b = _mm512_permutexvar_ps(_mm512_srli_epi32(packed, 4), values);
                    } else {
                        a = _mm512_cvtepi32_ps(_mm512_and_si512(packed, _mm512_set1_epi32(15)));
                        b = _mm512_cvtepi32_ps(_mm512_srli_epi32(packed, 4));
                    }
                    const auto v0 = _mm512_fmadd_ps(a, d0, m0);
                    const auto v1 = _mm512_fmadd_ps(b, d1, m1);
                    for (int t = 0; t < N; ++t) {
                        const auto f = _mm512_set1_ps(x[(i+t) * k + col + j]);
                        lo[t] = _mm512_fmadd_ps(v0, f, lo[t]);
                        hi[t] = _mm512_fmadd_ps(v1, f, hi[t]);
                    }
                }
            }
            for (int t = 0; t < N; ++t) {
                interleave(y + (i+t) * m + row, lo[t], hi[t]);
            }
        };
        int i = 0;
        for (; i + 8 <= n; i += 8) block.template operator()<8>(i);
        for (; i + 4 <= n; i += 4) block.template operator()<4>(i);
        if (i + 2 <= n) { block.template operator()<2>(i); i += 2; }
        if (i < n) block.template operator()<1>(i);
    }
    return 0;
}
