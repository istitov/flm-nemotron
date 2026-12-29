// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
// Empirical XDNA 2 arithmetic for normal finite model operands. See align.py.
// Input and coefficient pairs are little-endian BF16, upper half consumed first.
#pragma once
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cmath>
#include <immintrin.h>

namespace nano::aligned {
inline __m512i exponent(__m512 a) {
    return _mm512_and_si512(_mm512_castps_si512(a), _mm512_set1_epi32(0x7f800000));
}

// If |small| < 2^e, adding a power of two of the same sign rounds it
// to the nearest multiple of 2^(e-23), with ties to even. For an exact
// BF16 product on the same or a larger binade (at most three larger),
// both the addition and subtraction are exact: it has at most 16 bits.
inline __m512 quantize(__m512 small, __m512i power) {
    auto sign = _mm512_and_si512(_mm512_castps_si512(small), _mm512_set1_epi32(INT32_MIN));
    auto offset = _mm512_castsi512_ps(_mm512_or_si512(sign, power));
    return _mm512_sub_ps(_mm512_add_ps(small, offset), offset);
}

inline __m512 accumulate(__m512 a, __m512 b, __m512 c) {
    auto p = _mm512_mul_ps(b, c);
    auto ea = exponent(a);
    // e(b) + e(c) - 2, using biased input exponents before normalization.
    auto ep =
        _mm512_sub_epi32(_mm512_add_epi32(exponent(b), exponent(c)), _mm512_set1_epi32(129 << 23));
    auto choose =
        _mm512_cmpgt_epi32_mask(ep, ea) & _mm512_cmp_ps_mask(p, _mm512_setzero_ps(), _CMP_NEQ_OQ);
    auto small = _mm512_mask_blend_ps(choose, p, a);
    auto large = _mm512_mask_blend_ps(choose, a, p);
    auto power = _mm512_mask_blend_epi32(choose, ea, ep);
    return _mm512_add_ps(large, quantize(small, power));
}

inline __m512 merge(__m512 a, __m512 b) {
    auto ea = exponent(a), eb = exponent(b);
    auto choose = _mm512_cmpgt_epi32_mask(eb, ea);
    auto small = _mm512_mask_blend_ps(choose, b, a);
    auto large = _mm512_mask_blend_ps(choose, a, b);
    auto rounded = quantize(small, _mm512_max_epi32(ea, eb));
    // With equal exponents the two FP32 inputs already share a grid.
    return _mm512_add_ps(large,
                         _mm512_mask_mov_ps(rounded, _mm512_cmpeq_epi32_mask(ea, eb), small));
}

inline __m512 first(__m512i z) {
    return _mm512_castsi512_ps(_mm512_and_si512(z, _mm512_set1_epi32(-65536)));
}
inline __m512 second(__m512i z) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(z, 16));
}
inline __m512 pair(__m512 a, __m512i b, __m512i c) {
    return accumulate(accumulate(a, first(b), first(c)), second(b), second(c));
}
inline __m512 weight(__m512 a, const uint16_t *p, __m512i limbs) {
    auto v = second(_mm512_cvtepu16_epi32(_mm256_load_si256((const __m256i *)p)));
    return accumulate(accumulate(a, v, first(limbs)), v, second(limbs));
}

// The input sum uses a vector subtraction. Rounding a negative total
// down can cross a power of two, leaving one more bit in the total than
// in the subtraction grid. Round that bit to even before taking the
// difference. The dot residual instead uses a multiply-subtract by 1.
inline float residual(float total, float high) {
    auto x = std::bit_cast<uint32_t>(total);
    auto h = std::bit_cast<uint32_t>(high);
    if ((h & 0x7f800000u) > (x & 0x7f800000u))
        x = (x + ((x >> 1) & 1u)) & ~1u;
    return std::bit_cast<float>(x) - high;
}

// aie::reduce_add uses the same aligned addition at every butterfly.
// The low lane after the last stage contains the sum of all 32 inputs.
template <class BF> inline float reduce(const BF *p) {
    auto load = [](const BF *ptr) {
        auto z = _mm256_loadu_si256((const __m256i *)ptr);
        return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(z), 16));
    };
    auto x = merge(load(p), load(p + 16));
    x = merge(x, _mm512_shuffle_f32x4(x, x, 0xee));
    x = merge(x, _mm512_shuffle_f32x4(x, x, 0x55));
    x = merge(x, _mm512_permute_ps(x, 0xee));
    x = merge(x, _mm512_permute_ps(x, 0x55));
    return _mm512_cvtss_f32(x);
}

// All partial sums are integer multiples of the finest input unit.
// Bound the absolute sum for every choice of unsigned nibble coefficients
// by 15 times the larger of the positive and negative subtotals. Test the
// whole group first, then its two independent chains. A sum of fewer than
// 2^24 such units is exact on both paths. A slow chain never compromises
// the independent fast one, but the final addition must still align.
enum Rule : unsigned { Exact = 0, Even = 1, Odd = 2, Both = 3, Final = 4 };
template <class BF> inline unsigned rule(const BF *p) {
    int unit[2] = {128, 128};
    double bound[2][2]{};
    for (int j = 0; j < 32; ++j) {
        auto raw = std::bit_cast<uint16_t>(p[j]);
        int word = raw & 0x7fff;
        if (!word)
            continue;
        if (word < 128 || word >= 0x7f80)
            return Both;
        int bit = (word >> 7) - 127 - 7 + std::countr_zero(128u | (word & 127));
        if (bit < unit[j & 1])
            unit[j & 1] = bit;
        bound[j & 1][raw >> 15] += std::abs(double(float(p[j])));
    }
    auto fits = [](double positive, double negative, int u) {
        return 15 * std::max(positive, negative) < std::ldexp(1., u + 24);
    };
    if (fits(bound[0][0] + bound[1][0], bound[0][1] + bound[1][1], std::min(unit[0], unit[1])))
        return Exact;
    unsigned mask = 0;
    for (int i = 0; i < 2; ++i)
        if (!fits(bound[i][0], bound[i][1], unit[i]))
            mask |= 1u << i;
    return mask ? mask : Final;
}
} // namespace nano::aligned
