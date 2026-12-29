// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
// A CPU tail for simultaneous execution with the complete 1024-row NPU rounds.
// Inputs and coefficients are already BF16. Keep the two alternating chains,
// split each reduced dot into a high and a low part, and add low first.
#pragma once
#include "gemv.hpp"
#include <immintrin.h>
#include <bit>
#include <array>
#ifdef NANO_ALIGNED
#ifndef NANO_FLOOR_LIMBS
#error "Projection alignment requires downward BF16 limbs"
#endif
#include "aligned.hpp"
#endif
namespace nano::tail {
// Use the compiler's BF16 intrinsic type, which differs between toolchains.
// Reinterpret packed lanes without a floating-point conversion.
using Bf16Pairs = decltype(_mm512_cvtne2ps_pbh(_mm512_setzero_ps(), _mm512_setzero_ps()));
static_assert(sizeof(Bf16Pairs) == sizeof(__m512i));
static_assert(sizeof(bf16) == 2 && std::endian::native == std::endian::little);
inline uint16_t bits(float v) { return std::bit_cast<uint16_t>(bf16(v)); }
inline uint32_t pair(uint16_t first, uint16_t second) {
    // vdpbf16ps consumes the upper half before the lower one.
    return (uint32_t(first) << 16) | second;
}
struct Dot {
    // The device rounds both intermediate BF16 limbs toward negative
    // infinity. This only changes the group sums. Input packing remains
    // round-to-nearest-even, just like the unmodified host path.
    static uint16_t limb(float v) {
#ifdef NANO_FLOOR_LIMBS
        auto u = std::bit_cast<uint32_t>(v);
        return (u + ((u >> 31) ? 65535u : 0u)) >> 16;
#else
        return bits(v);
#endif
    }
    uint32_t sums;
    uint32_t x[8][2];
#ifdef NANO_ALIGNED
    unsigned rule;
#endif
    void assign(const bf16 *p) {
#ifdef NANO_ALIGNED
        rule = aligned::rule(p);
#endif
        float block[32];
        for (int j = 0; j < 32; ++j)
            block[j] = float(p[j]);
        for (int width = 16; width; width /= 2)
            for (int j = 0; j < width; ++j)
                block[j] += block[width + j];
#ifdef NANO_ALIGNED
        const float total = rule == aligned::Exact ? block[0] : aligned::reduce(p);
#else
        const float total = block[0];
#endif
        auto hi = limb(total);
        float high = std::bit_cast<float>(uint32_t(hi) << 16);
#ifdef NANO_ALIGNED
        sums = pair(limb(aligned::residual(total, high)), hi);
#else
        sums = pair(limb(total - high), hi);
#endif
        for (int i = 0; i < 8; i++)
            for (int j = 0; j < 2; j++)
                x[i][j] = pair(std::bit_cast<uint16_t>(p[4 * i + j]),
                               std::bit_cast<uint16_t>(p[4 * i + j + 2]));
    }
};
struct alignas(64) Group {
    uint16_t scale[16], bias[16];
    uint8_t q[8][32];

    void assign(const uint8_t *block, int row, int g) {
        std::memcpy(scale, block + 2 * (32 * g + row), 32);
        std::memcpy(bias, block + 512 + 2 * (32 * g + row), 32);
        const uint8_t *src = block + 1024 + (row / 16) * 2048 + 256 * g;
        for (int i = 0; i < 8; ++i) {
            for (int c = 0; c < 16; c++) {
                auto at = [&](int off) {
                    return (src[(i * 4 + off) * 8 + c / 2] >> ((c & 1) * 4)) & 15;
                };
                q[i][2 * c] = at(2) | (at(3) << 4);
                q[i][2 * c + 1] = at(0) | (at(1) << 4);
            }
        }
    }

    static Bf16Pairs dup(const uint16_t *p) {
        auto z = _mm512_cvtepu16_epi32(_mm256_load_si256((const __m256i *)p));
        return std::bit_cast<Bf16Pairs>(_mm512_or_si512(z, _mm512_slli_epi32(z, 16)));
    }
    static Bf16Pairs bc(uint32_t x) {
        return std::bit_cast<Bf16Pairs>(_mm512_set1_epi32(std::bit_cast<int32_t>(x)));
    }
    template <unsigned rule> __m512 dot(const Dot &v, __m512i lookup) const {
        auto a = _mm512_setzero_ps(), b = a;
#if defined(__GNUC__)
#pragma GCC unroll 8
#endif
        for (int j = 0; j < 8; ++j) {
            auto packed = _mm512_cvtepu8_epi16(_mm256_load_si256((const __m256i *)q[j]));
            auto even = std::bit_cast<Bf16Pairs>(_mm512_permutexvar_epi16(packed, lookup));
            auto odd = std::bit_cast<Bf16Pairs>(_mm512_permutexvar_epi16(_mm512_srli_epi16(packed, 4), lookup));
#ifdef NANO_ALIGNED
            if constexpr (rule & aligned::Even)
                a = aligned::pair(a, std::bit_cast<__m512i>(even), std::bit_cast<__m512i>(bc(v.x[j][0])));
            else
#endif
                a = _mm512_dpbf16_ps(a, even, bc(v.x[j][0]));
#ifdef NANO_ALIGNED
            if constexpr (rule & aligned::Odd)
                b = aligned::pair(b, std::bit_cast<__m512i>(odd), std::bit_cast<__m512i>(bc(v.x[j][1])));
            else
#endif
                b = _mm512_dpbf16_ps(b, odd, bc(v.x[j][1]));
        }
#ifdef NANO_ALIGNED
        if constexpr (rule != aligned::Exact)
            return aligned::merge(a, b);
#endif
        return _mm512_add_ps(a, b);
    }
    __m512 apply(const Dot &v, __m512 accumulator, __m512i lookup) const {
#ifdef NANO_ALIGNED
        __m512 t;
        switch (v.rule) {
        case aligned::Exact: t = dot<aligned::Exact>(v, lookup); break;
        case aligned::Even: t = dot<aligned::Even>(v, lookup); break;
        case aligned::Odd: t = dot<aligned::Odd>(v, lookup); break;
        case aligned::Final: t = dot<aligned::Final>(v, lookup); break;
        default: t = dot<aligned::Both>(v, lookup); break;
        }
#else
        auto t = dot<0>(v, lookup);
#endif
#ifdef NANO_FLOOR_LIMBS
        auto raw = _mm512_castps_si512(t);
        auto sign = _mm512_srai_epi32(raw, 31);
        auto base = _mm512_add_epi32(raw, _mm512_srli_epi32(sign, 16));
        auto upper = _mm512_set1_epi32(-65536);
        auto high = _mm512_castsi512_ps(_mm512_and_si512(base, upper));
        // t - high is nonnegative, so discarding its low bits also rounds down.
        auto low = _mm512_castps_si512(_mm512_sub_ps(t, high));
        auto limbs = _mm512_or_si512(_mm512_srli_epi32(base, 16), _mm512_and_si512(low, upper));
#else
        auto hi = _mm512_cvtneps_pbh(t);
        auto lo = _mm512_cvtneps_pbh(_mm512_sub_ps(t, _mm512_cvtpbh_ps(hi)));
        auto limbs = _mm512_or_si512(_mm512_cvtepu16_epi32((__m256i)hi),
                                     _mm512_slli_epi32(_mm512_cvtepu16_epi32((__m256i)lo), 16));
#endif
#ifdef NANO_ALIGNED
        accumulator = aligned::weight(accumulator, scale, limbs);
        return aligned::weight(accumulator, bias, std::bit_cast<__m512i>(bc(v.sums)));
#else
        accumulator = _mm512_dpbf16_ps(accumulator, dup(scale), std::bit_cast<Bf16Pairs>(limbs));
        return _mm512_dpbf16_ps(accumulator, dup(bias), bc(v.sums));
#endif
    }
};
static_assert(sizeof(Group) == 320);
struct Rows {
    int m, k;
    std::vector<Group> groups;
    std::vector<Dot> input;
    alignas(64) uint16_t lut[32];

    Rows(const u8 *src, int rows, int cols) : m(rows), k(cols) {
        check(m >= 0 && m % 32 == 0 && k > 0 && k % 32 == 0 && k <= 12544, "CPU tail geometry");
        groups.resize(size_t(m / 16) * (k / 32));
        input.resize(k / 32);
        for (int i = 0; i < 32; i++)
            lut[i] = bits(i % 16);
        const int stride = (k + 255) / 256;
#pragma omp parallel for schedule(static)
        for (int r = 0; r < m / 16; ++r)
            for (int g = 0; g < k / 32; ++g)
                groups[r * (k / 32) + g].assign(src + (size_t(r / 2) * stride + g / 8) * 5120,
                                                (r % 2) * 16, g % 8);
    }

    void evaluate(const bf16 *x, float *out) {
        if (!m)
            return;
        for (int g = 0; g < k / 32; ++g)
            input[g].assign(x + g * 32);
#pragma omp parallel for schedule(static)
        for (int r = 0; r < m / 16; ++r) {
            auto lookup = _mm512_load_si512(lut);
            auto sum = _mm512_setzero_ps();
            auto w = groups.data() + size_t(r) * (k / 32);
            for (int g = 0; g < k / 32; ++g)
                sum = w[g].apply(input[g], sum, lookup);
            _mm512_storeu_ps(out + r * 16, sum);
        }
    }
};

inline int npu_rows(int rows, int mode) {
    if (mode == 0 || rows == KV)
        return rows;
    if (mode == 3) {
        if (rows == D)
            return 2048;
        if (rows == P)
            return 11 * 1024;
        if (rows == F)
            return 8 * 1024;
        if (rows == Q)
            return 3 * 1024;
    }
    throw std::invalid_argument("unsupported Nano projection shape");
}

struct Split {
    int m, k, first;
#ifndef NANO_ONE_LAYOUT
    buffer<u8> partial;
#endif
    gemv::Projection dev;
    gemv::Plan &plan;
    Rows host;
    static size_t bytes(int rows, int cols) { return size_t(rows) * ((cols + 255) / 256) * 160; }
    Split(gemv::Device &engine, buffer<u8> &src, int rows, int cols, int mode)
        : m(rows), k(cols), first(npu_rows(m, mode)),
#ifdef NANO_ONE_LAYOUT
          // The matrix prefill still sees the entire buffer, including the CPU suffix.
          dev(engine, src, m, k),
#else
          partial(src.data(), bytes(first, k)), dev(engine, partial, first, k),
#endif
          plan(engine.get((first + 1023) / 1024 * 1024, dev.plan.k)),
          host(src.data() + bytes(first, k), m - first, k) {
        check(src.size() == bytes(m, k), "size mismatch");
    }

    void run(const float *in, float *out) {
        if (first == m) {
            dev.run(in, out);
            return;
        }
        auto t = Clock::now();
        timing::Span timer(t, "partition", m, k);
        plan.pack(in, k, timer);
        timer.at(2);
        auto &&op = dev.fixed.bind(plan.app, plan.y, dev.w, plan.x);
        timer.at(3);
        op.start();
        timer.at(4);
        host.evaluate(plan.x.data(), out + first);
        check(completed(op), "NPU tail projection failed");
        timer.at(5);
        plan.y.sync_from_device();
        timer.at(6);
        std::copy_n(plan.y.data(), first, out);
        ++dev.dev.calls;
        dev.dev.input_bytes += gemv::Packet * sizeof(bf16);
        dev.dev.output_bytes += plan.m * sizeof(float);
        dev.dev.weight_bytes += size_t(plan.m) * plan.k * 5 / 8;
        timer.finish();
        dev.dev.elapsed += seconds(t);
    }
};
} // namespace nano::tail
