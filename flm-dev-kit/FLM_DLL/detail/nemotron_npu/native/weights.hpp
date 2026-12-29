// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
// The supported files have matching logical layers, but distinct keys and layouts.
#pragma once
#include "variant.hpp"
#include "scan.hpp"
#include <climits>
#include "causal_lm.hpp"
#include <bit>
#include <cstring>
#include <array>
#include <functional>
#include <string_view>

namespace nano {
constexpr int D = 3136, F = 12544, V = 131072, A = 40, B = 8, E = 128, Q = A * E, KV = B * E;
constexpr int P = I + C + H;
constexpr std::string_view pattern = "M-M-M-MM-M-M*-M-M*-M-M-M*-M-M-MM*-MMM-M-M-";
static_assert(pattern.size() == 42);
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
inline float bf(const uint8_t *src) {
    uint16_t bits;
    std::memcpy(&bits, src, sizeof(bits));
    return std::bit_cast<float>(uint32_t(bits) << 16);
}
inline Vec unpack(const bytes &packed, int rows, int cols, bool q8) {
    int tiles = (cols + 255) / 256, unit = q8 ? 8704 : 5120;
    check(rows % 32 == 0 && packed.size() == size_t(rows / 32) * tiles * unit,
          "bad quantized size");
    Vec result(size_t(rows) * cols);
#pragma omp parallel for schedule(static)
    for (int rb = 0; rb < rows / 32; ++rb) {
        for (int cb = 0; cb < tiles; ++cb) {
            const uint8_t *data = packed.data() + (size_t(rb) * tiles + cb) * unit;
            int width = std::min(256, cols - cb * 256);
            for (int r = 0; r < 32; ++r) {
                float *out = result.data() + size_t(rb * 32 + r) * cols + cb * 256;
                for (int g = 0; g < width / 32; ++g) {
                    const uint8_t *scale = data + 2 * (g * 32 + r);
                    float d = bf(scale), m = q8 ? 0.f : bf(scale + 512);
                    if (q8) {
                        auto q = reinterpret_cast<const int8_t *>(data + 512);
                        for (int j = 32 * g; j < 32 * (g + 1); ++j)
                            out[j] = d * q[(r / 16) * 4096 + j * 16 + (r % 16)];
                    } else {
                        const uint8_t *q = data + 1024 + (r / 16) * 2048 + (r % 16) / 2;
                        for (int j = 32 * g; j < 32 * (g + 1); ++j)
                            out[j] = d * ((q[j * 8] >> ((r % 2) * 4)) & 15) + m;
                    }
                }
            }
        }
    }
    finite(result);
    return result;
}

// CPU-only control. Group the original nibbles by row, with the two
// BF16 coefficients expanded once. No values are requantized.
struct RowGroup {
    float scale, minimum;
    uint8_t pairs[16];

    void expand(float *out) const {
#pragma omp simd
        for (int j = 0; j < 16; ++j) {
            out[j] = scale * float(pairs[j] & 15) + minimum;
            out[16 + j] = scale * float(pairs[j] >> 4) + minimum;
        }
    }
};
static_assert(sizeof(RowGroup) == 24);
inline std::vector<RowGroup> row_groups(const bytes &src, int rows, int cols) {
    const int tiles = (cols + 255) / 256;
    check(rows > 0 && cols > 0 && rows % 32 == 0 && cols % 32 == 0 &&
              src.size() == size_t(rows / 32) * tiles * 5120,
          "Q4 row geometry");
    std::vector<RowGroup> out(size_t(rows) * (cols / 32));
    int bad = 0;
#pragma omp parallel for schedule(static) reduction(| : bad)
    for (int row = 0; row < rows; ++row) {
        const int r = row % 32, shift = 4 * (r % 2);
        for (int g = 0; g < cols / 32; ++g) {
            auto &dst = out[size_t(row) * (cols / 32) + g];
            auto tile = src.data() + (size_t(row / 32) * tiles + g / 8) * 5120;
            auto scale = tile + 2 * ((g % 8) * 32 + r);
            dst.scale = bf(scale);
            dst.minimum = bf(scale + 512);
            bad |= !std::isfinite(dst.scale) || !std::isfinite(dst.minimum);
            auto first = tile + 1024 + (r / 16) * 2048 + (r % 16) / 2 + (g % 8) * 256;
            for (int j = 0; j < 16; ++j) {
                unsigned lo = (first[j * 8] >> shift) & 15;
                unsigned hi = (first[j * 8 + 128] >> shift) & 15;
                dst.pairs[j] = uint8_t(lo | (hi << 4));
            }
        }
    }
    check(!bad, "nonfinite Q4 coefficients");
    return out;
}

struct Linear {
    int rows, cols;
    Vec cpu;
    std::function<void(const float *, float *)> dot;
    bool round_input = false;
    bool decode_only = false;
    std::vector<RowGroup> compact;
    using Batch = std::function<void(int, const float *, float *)>;
    Batch batch;
    int threshold = 257;
};
struct Reader {
    Q4NX &file;
    bool packed;
    bool round_input = false, decode_only = false, compact = false;
    std::function<void(Linear &, buffer<u8> &)> attach;
    int threshold = 257;
    std::string stem;
    explicit Reader(Q4NX &f) : Reader(f, f.has_tensor("model.embed_tokens.weight")) {}
    Reader(Q4NX &f, bool is_q4nx)
        : file(f), packed(is_q4nx), stem(packed ? "model." : "backbone.") {}
    bytes read(const std::string &key, const std::string &type, const std::vector<size_t> &dims) {
        check(file.has_tensor(key), "missing tensor " + key);
        auto m = file.get_tensor_metadata(key);
        check(m.shape == dims && m.dtype == type && m.offsets.size() == 2 &&
                  m.offsets[1] - m.offsets[0] == m.byte_size,
              "unexpected metadata " + key);
        bytes data;
        auto found = file.load_weights(data, key);
        check(found == type && data.size() == m.byte_size, "weight size " + key);
        return data;
    }
    Vec plain(const std::string &key, std::vector<size_t> dims, bool fp32 = false) {
        auto src = read(key, fp32 ? "F32" : "BF16", dims);
        Vec v(src.size() / (fp32 ? 4 : 2));
        if (fp32)
            std::memcpy(v.data(), src.data(), src.size());
        else {
#pragma omp parallel for schedule(static) if (v.size() > 1000000)
            for (size_t j = 0; j < v.size(); ++j)
                v[j] = bf(src.data() + 2 * j);
        }
        finite(v);
        return v;
    }
    Vec matrix(const std::string &key, int rows, int cols, bool head = false) {
        if (!packed)
            return plain(key, {size_t(rows), size_t(cols)});
        auto src =
            read(key, "I8", {size_t(rows / 32) * ((cols + 255) / 256), size_t(head ? 8704 : 5120)});
        return unpack(src, rows, cols, head);
    }
    Linear projection(const std::string &key, int rows, int cols) {
        Linear result{rows, cols, {}, {}, round_input, decode_only, {}, {}, threshold};
        if (compact) {
            check(packed && !attach && !decode_only && !round_input, "CPU compact policy");
            auto src = read(key, "I8", {size_t(rows / 32) * ((cols + 255) / 256), 5120});
            result.compact = row_groups(src, rows, cols);
            return result;
        }
        if (!attach || decode_only)
            result.cpu = matrix(key, rows, cols);
        if (attach) {
            check(packed, "NPU projections require Q4NX");
            buffer<u8> codes;
            check(file.load_weights(codes, key) == "I8", "expected packed matrix " + key);
            attach(result, codes);
            check(bool(result.dot), "missing decoder projection");
        }
        return result;
    }
};
struct Block {
    Vec norm;
    Linear first{}, second{}, key{}, value{};
    Vec conv, bias, decay, delta_bias, skip, gate_norm;

    void load(Reader &r, int idx) {
        auto base = r.stem + "layers." + std::to_string(idx) + ".";
        auto mixer = base + "mixer.";
        norm = r.plain(base + "norm.weight", {D});
        switch (pattern.at(idx)) {
        case 'M': {
            first = r.projection(mixer + "in_proj.weight", P, D);
            second = r.projection(mixer + "out_proj.weight", D, I);
            bias = r.plain(mixer + "conv1d.bias", {C});
            gate_norm = r.plain(mixer + "norm.weight", {I});
            delta_bias = r.plain(mixer + "dt_bias", {H}, r.packed);
            skip = r.plain(mixer + "D", {H}, r.packed);
            if (r.packed) {
                decay = r.plain(mixer + "A", {H}, true);
                conv = r.plain(mixer + "conv1d.weight", {4, C});
            } else {
                decay = r.plain(mixer + "A_log", {H});
                for (auto &a : decay)
                    a = -std::exp(a);
                auto raw = r.plain(mixer + "conv1d.weight", {C, 1, 4});
                conv.resize(4 * C);
                for (int i = 0; i < C; ++i)
                    for (int j = 0; j < 4; ++j)
                        conv[j * C + i] = raw[i * 4 + j];
            }
            check(std::all_of(decay.begin(), decay.end(),
                              [](float f) { return std::isfinite(f) && f <= 0; }),
                  "invalid decay coefficient");
            break;
        }
        case '-':
            first = r.projection(mixer + "up_proj.weight", F, D);
            second = r.projection(mixer + "down_proj.weight", D, F);
            break;
        case '*':
            first = r.projection(mixer + "q_proj.weight", Q, D);
            key = r.projection(mixer + "k_proj.weight", KV, D);
            value = r.projection(mixer + "v_proj.weight", KV, D);
            second = r.projection(mixer + "o_proj.weight", D, Q);
            break;
        }
    }
};
} // namespace nano
