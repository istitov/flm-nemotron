// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
// Nano 4B grouped query attention. Preserve causal order, FP32 reductions
// and the FP64 softmax denominator. The live cache retains token-major order.
#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include <immintrin.h>

namespace nano::prefill {
constexpr int Heads = 40, Groups = 8, Width = 128, Ratio = Heads / Groups;
constexpr int Queries = 20, Stripe = 48;

inline float score(const float *query, const float *key) {
    float dot = 0;
#pragma omp simd reduction(+ : dot)
    for (int l = 0; l < Width; ++l)
        dot += query[l] * key[l];
    return dot / std::sqrt(float(Width));
}

inline void mix(float *out, const float *weights, const float *values, int n) {
    __m512 sum[Width / 16];
#pragma GCC unroll 8
    for (int l = 0; l < Width / 16; ++l)
        sum[l] = _mm512_loadu_ps(out + 16 * l);
    for (int j = 0; j < n; ++j) {
        auto w = _mm512_set1_ps(weights[j]);
#pragma GCC unroll 8
        for (int l = 0; l < Width / 16; ++l)
            sum[l] = _mm512_fmadd_ps(w, _mm512_loadu_ps(values + j * Width + 16 * l), sum[l]);
    }
#pragma GCC unroll 8
    for (int l = 0; l < Width / 16; ++l)
        _mm512_storeu_ps(out + 16 * l, sum[l]);
}

inline void attend(int n, int past, const float *query, const float *keys, const float *values,
                   float *output) {
    const int size = past + n;
    // Each worker handles whole KV groups. A stripe of the packed head fits
    // in the L1 cache and serves up to four adjacent positions at a time.
#pragma omp parallel
    {
        std::vector<float> k(size * Width), v(size * Width), logits(Queries * size);
#pragma omp for schedule(static)
        for (int group = 0; group < Groups; ++group) {
            for (int j = 0; j < size; ++j) {
                int offset = (j * Groups + group) * Width;
                std::copy_n(keys + offset, Width, k.data() + j * Width);
                std::copy_n(values + offset, Width, v.data() + j * Width);
            }
            auto row = [&](int i) {
                return ((i / Ratio) * Heads + group * Ratio + i % Ratio) * Width;
            };
            for (int base = 0; base < n * Ratio; base += Queries) {
                const int count = std::min(n * Ratio - base, Queries);
                auto end = [&](int r) { return past + 1 + (base + r) / Ratio; };
                const int stop = end(count - 1);
                float peaks[Queries];
                std::fill_n(peaks, count, -std::numeric_limits<float>::infinity());
                for (int start = 0; start < stop; start += Stripe) {
                    for (int r = 0; r < count; ++r) {
                        auto q = query + row(base + r);
                        auto z = logits.data() + r * size;
                        const int limit = std::min(start + Stripe, end(r));
                        auto peak = peaks[r];
                        for (int j = start; j < limit; ++j) {
                            z[j] = score(q, k.data() + j * Width);
                            peak = std::max(peak, z[j]);
                        }
                        peaks[r] = peak;
                    }
                }
                for (int r = 0; r < count; ++r) {
                    auto z = logits.data() + r * size;
                    double sum = 0;
                    const int limit = end(r);
                    for (int j = 0; j < limit; ++j) {
                        z[j] = std::exp(z[j] - peaks[r]);
                        sum += z[j];
                    }
#pragma omp simd
                    for (int j = 0; j < limit; ++j)
                        z[j] = float(z[j] / sum);
                }
                for (int start = 0; start < stop; start += Stripe) {
                    for (int r = 0; r < count; ++r) {
                        const int width = std::min(Stripe, end(r) - start);
                        if (width > 0)
                            mix(output + row(base + r), logits.data() + r * size + start,
                                v.data() + start * Width, width);
                    }
                }
            }
        }
    }
}
} // namespace nano::prefill
