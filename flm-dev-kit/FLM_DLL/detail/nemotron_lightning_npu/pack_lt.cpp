// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
// Fit each 32-weight group independently and serialize the Q4_1 payload.
// Input is BF16, output is in the projection kernel's 32 x 256 block layout.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace {
float expand(uint16_t x) { return std::bit_cast<float>(uint32_t(x) << 16); }
uint16_t bf(float x) {
    uint32_t b = std::bit_cast<uint32_t>(x);
    return uint16_t((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}
struct Group {
    uint16_t step, bias;
    uint8_t q[32];
};

bool fit(const uint16_t *src, Group &out) {
    alignas(64) float row[32], codes[32];
    float lo = expand(src[0]), hi = lo;
    for (int j = 0; j < 32; ++j) {
        float a = expand(src[j]);
        if (!std::isfinite(a) || std::abs(a) > 1e10f)
            return false;
        row[j] = a;
        lo = std::min(lo, a);
        hi = std::max(hi, a);
    }
    if (lo == hi) {
        out = {0, bf(lo), {}};
        return true;
    }
    float d = (hi - lo) / 15.f, m = lo, best = std::numeric_limits<float>::infinity();
    // Start at min/max. Refit the affine scale and intercept for the current
    // integer codes. Keep the best actual BF16 fit, including the first one.
    for (int it = 0; it < 4; ++it) {
        d = expand(bf(d));
        m = expand(bf(m));
        if (!(d > 0) || !std::isfinite(1.f / d))
            break;
        const float inv = 1.f / d;
        float xx = 0, xq = 0, qq = 0, sum = 0, err = 0;
#pragma omp simd reduction(+ : xx, xq, qq, sum, err)
        for (int j = 0; j < 32; ++j) {
            float a = row[j];
            float q = std::clamp(std::nearbyint((a - m) * inv), 0.f, 15.f);
            float e = (q * d + m) - a;
            codes[j] = q;
            xx += a;
            xq += a * q;
            qq += q * q;
            sum += q;
            err += e * e;
        }
        if (err >= best)
            break;
        best = err;
        out.step = bf(d);
        out.bias = bf(m);
        for (int j = 0; j < 32; ++j)
            out.q[j] = uint8_t(codes[j]);
        float det = 32.f * qq - sum * sum;
        if (det <= 0.f || err == 0.f)
            break;
        float next = (32.f * xq - xx * sum) / det;
        float offset = (xx - next * sum) * (1.f / 32.f);
        if (bf(next) == out.step && bf(offset) == out.bias)
            break;
        d = next;
        m = offset;
    }
    return std::isfinite(best);
}
} // namespace

extern "C" int lightning_pack(const uint16_t *src, int rows, int cols, uint8_t *dst, size_t bytes) {
    if (!src || !dst || rows < 32 || rows % 32 || cols < 32 || cols % 32 || rows > 16384 ||
        cols > 12544)
        return -1;
    int tiles = (cols + 255) / 256;
    if (size_t(rows / 32) * tiles * 5120 != bytes)
        return -2;
    int failed = 0;
#pragma omp parallel for schedule(static) reduction(| : failed)
    for (int row = 0; row < rows; row += 32) {
        for (int cb = 0; cb < tiles; ++cb) {
            uint8_t *block = dst + (size_t(row / 32) * tiles + cb) * 5120;
            std::memset(block, 0, 5120);
            for (int r = 0; r < 32; ++r) {
                for (int g = 0; g < 8 && 256 * cb + 32 * g < cols; ++g) {
                    Group data{};
                    if (!fit(src + size_t(row + r) * cols + cb * 256 + g * 32, data)) {
                        failed = 1;
                        continue;
                    }
                    int pos = 2 * (32 * g + r);
                    std::memcpy(block + pos, &data.step, 2);
                    std::memcpy(block + pos + 512, &data.bias, 2);
                    uint8_t *q = block + 1024 + (r / 16) * 2048 + (r % 16) / 2 + g * 256;
                    for (int j = 0; j < 32; ++j)
                        q[8 * j] |= uint8_t(data.q[j] << ((r % 2) * 4));
                }
            }
        }
    }
    return failed ? -3 : 0;
}

extern "C" int lightning_expand(const uint8_t *src, size_t bytes, int rows, int cols, float *dst) {
    if (!src || !dst || rows < 32 || rows % 32 || cols < 32 || cols % 32 || rows > 16384 ||
        cols > 12544)
        return -1;
    int tiles = (cols + 255) / 256;
    if (size_t(rows / 32) * tiles * 5120 != bytes)
        return -2;
#pragma omp parallel for schedule(static)
    for (int row = 0; row < rows; row += 32) {
        for (int cb = 0; cb < tiles; ++cb) {
            const uint8_t *block = src + (size_t(row / 32) * tiles + cb) * 5120;
            for (int r = 0; r < 32; ++r) {
                const uint8_t *q = block + 1024 + (r / 16) * 2048 + (r % 16) / 2;
                float *out = dst + size_t(row + r) * cols + 256 * cb;
                for (int g = 0; g < 8 && 256 * cb + 32 * g < cols; ++g) {
                    int pos = 2 * (32 * g + r);
                    uint16_t d, m;
                    std::memcpy(&d, block + pos, 2);
                    std::memcpy(&m, block + pos + 512, 2);
                    float step = expand(d), bias = expand(m);
#pragma omp simd
                    for (int j = 32 * g; j < 32 * (g + 1); ++j)
                        out[j] = step * ((q[8 * j] >> ((r % 2) * 4)) & 15) + bias;
                }
            }
        }
    }
    return 0;
}
