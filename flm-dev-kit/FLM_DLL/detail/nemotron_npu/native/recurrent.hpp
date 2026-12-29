// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
// Nano 4B CPU recurrence. Keep all five slices of one head in flight.
// Each state element and result follows the same ordered FP32 operations
// as the GCC 15 AVX-512 reference. No changes to the saved state layout.
#pragma once
#include <cmath>
#include <immintrin.h>
#include <cstddef>

namespace nano::prefill {
inline bool all_finite(const float *p, size_t count) {
    size_t i = 0;
    // QNaN, SNaN and either infinity. Include subnormals and both zeros.
    for (; i + 16 <= count; i += 16)
        if (_mm512_fpclass_ps_mask(_mm512_loadu_ps(p + i), 0x99))
            return false;
    for (; i < count; ++i)
        if (!std::isfinite(p[i]))
            return false;
    return true;
}

inline void recurrent(int tokens, const float *xbc, const float *alpha, const float *dt,
                      const float *skip, float *state, float *output) {
    constexpr int Heads = 96, Groups = 8, Width = 80, StateWidth = 128;
    constexpr int Inner = Heads * Width, Channels = Inner + 2 * Groups * StateWidth;
    constexpr int Count = Width / 16;
#pragma omp parallel for schedule(static)
    for (int h = 0; h < Heads; ++h) {
        const int group = h / (Heads / Groups);
        auto s = state + h * Width * StateWidth;
        auto d = _mm512_set1_ps(skip[h]);
        for (int t = 0; t < tokens; ++t) {
            auto row = xbc + t * Channels;
            auto b = row + Inner + group * StateWidth;
            auto c = b + Groups * StateWidth;
            auto decay = _mm512_set1_ps(alpha[t * Heads + h]);
            auto scale = _mm512_set1_ps(dt[t * Heads + h]);
            __m512 sum[Count], step[Count];
#pragma GCC unroll 5
            for (int l = 0; l < Count; ++l) {
                auto x = _mm512_loadu_ps(row + h * Width + l * 16);
                sum[l] = _mm512_mul_ps(x, d);
                step[l] = _mm512_mul_ps(x, scale);
            }
            for (int k = 0; k < StateWidth; ++k) {
                auto gain = _mm512_set1_ps(b[k]);
                auto read = _mm512_set1_ps(c[k]);
#pragma GCC unroll 5
                for (int l = 0; l < Count; ++l) {
                    auto ptr = s + (l * StateWidth + k) * 16;
                    auto drive = _mm512_mul_ps(step[l], gain);
                    auto value = _mm512_fmadd_ps(_mm512_loadu_ps(ptr), decay, drive);
                    _mm512_storeu_ps(ptr, value);
                    sum[l] = _mm512_fmadd_ps(value, read, sum[l]);
                }
            }
#pragma GCC unroll 5
            for (int l = 0; l < Count; ++l)
                _mm512_storeu_ps(output + t * Inner + h * Width + l * 16, sum[l]);
        }
    }
}
} // namespace nano::prefill
