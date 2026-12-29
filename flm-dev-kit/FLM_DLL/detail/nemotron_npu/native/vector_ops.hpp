// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
#pragma once
#include "weights.hpp"
#include <memory>
namespace nano {
struct Aux : Xdna {
    uint64_t attention_calls = 0;
    std::unique_ptr<Xdna> stream;
    explicit Aux(PacketEngine &engine) : Xdna(engine, 32) {
        stream = std::make_unique<Xdna>(engine, 128);
    }
    template <class Pack, class Unpack> void tasks(int op, int count, Pack pack, Unpack unpack) {
        for (int start = 0; start < count;) {
            int width = packets ? 32 : 16;
            bool many = Preview && stream && count - start > 128 - width;
            Xdna &ctl = many ? *stream : static_cast<Xdna &>(*this);
            int slots = many ? 128 : width;
            int active = std::min(count - start, slots);
            for (int j = 0; j < slots; ++j) {
                float *p = ctl.src + j * ni;
                p[0] = std::bit_cast<float>(j < active ? op : 0);
                if (j < active)
                    pack(start + j, p + 16);
            }
            ctl.active_lanes = packets ? std::min(active, 32) : 0;
            ctl.run(op);
            if (op == 7 || op == 8)
                ++attention_calls;
            for (int j = 0; j < active; ++j)
                unpack(start + j, ctl.dst + j * no);
            start += active;
        }
    }
    Vec norm(int n, const Vec &x, const Vec &w) {
        Vec y(x.size());
        tasks(
            1, n,
            [&](int t, float *p) {
                std::copy_n(x.data() + t * D, D, p);
                std::copy_n(w.data(), D, p + D);
            },
            [&](int t, float *p) { std::copy_n(p, D, y.data() + t * D); });
        return y;
    }
    void residual(int n, Vec &x, const Vec &y) {
        tasks(
            2, n,
            [&](int t, float *p) {
                std::copy_n(x.data() + t * D, D, p);
                std::copy_n(y.data() + t * D, D, p + D);
            },
            [&](int t, float *p) { std::copy_n(p, D, x.data() + t * D); });
    }
    // Two packets for the same tile in a single submission. The first
    // produces the residual. The second uses that exact on-tile result
    // and the following block's gamma, keeping both outputs for the host.
    void residual_norm(Vec &x, const Vec &y, const Vec &gamma, Vec &prepared) {
        check(packets && stream && x.size() == D && y.size() == D && gamma.size() == D,
              "bad chained RMS");
        auto &ctl = *stream;
        float *a = ctl.src, *b = ctl.src + 32 * ni;
        a[0] = std::bit_cast<float>(2);
        b[0] = std::bit_cast<float>(9);
        std::copy(x.begin(), x.end(), a + 16);
        std::copy(y.begin(), y.end(), a + 16 + D);
        std::copy(gamma.begin(), gamma.end(), b + 16);
        ctl.active_lanes = 1;
        packets->run(ctl, 9, 64);
        std::copy_n(ctl.dst, D, x.data());
        prepared.assign(ctl.dst + 32 * no, ctl.dst + 32 * no + D);
        finite(prepared);
    }
    void relu(int n, Vec &u) {
        tasks(
            3, n * 4, [&](int i, float *p) { std::copy_n(u.data() + i * D, D, p); },
            [&](int i, float *p) { std::copy_n(p, D, u.data() + i * D); });
        finite(u);
    }
    template <class Raw>
    void conv(int n, const Block &layer, Raw raw, Vec &xbc, Vec &dt, Vec &alpha) {
        static_assert(C == 16 * 608);
        auto pack_dt = [&](int t, float *p) {
            std::copy_n(raw(t) + C, H, p);
            std::copy_n(layer.delta_bias.data(), H, p + H);
            std::copy_n(layer.decay.data(), H, p + 2 * H);
        };
        auto unpack_dt = [&](int t, float *p) {
            std::copy_n(p, H, dt.data() + t * H);
            std::copy_n(p + H, H, alpha.data() + t * H);
        };
        const bool combine = packets && n == 1;
        tasks(
            4, n * 16 + int(combine),
            [&](int i, float *p) {
                if (combine && i == 16) {
                    p[-16] = std::bit_cast<float>(5);
                    pack_dt(0, p);
                    return;
                }
                int t = i / 16, offset = i % 16 * 608;
                for (int j = 0; j < 4; ++j) {
                    std::copy_n(raw(t - 3 + j) + offset, 608, p + j * 608);
                    std::copy_n(layer.conv.data() + j * C + offset, 608, p + (4 + j) * 608);
                }
                std::copy_n(layer.bias.data() + offset, 608, p + 8 * 608);
            },
            [&](int i, float *p) {
                if (combine && i == 16)
                    unpack_dt(0, p);
                else
                    std::copy_n(p, 608, xbc.data() + 608 * i);
            });
        if (!combine)
            tasks(5, n, pack_dt, unpack_dt);
        finite(xbc);
        finite(dt);
        finite(alpha);
    }
    void gate(int n, Vec &y, const Vec &u, const Vec &w) {
        static_assert(I == G * 960);
        tasks(
            6, n * G,
            [&](int i, float *p) {
                std::copy_n(y.data() + i * 960, 960, p);
                std::copy_n(u.data() + (i / G) * P + (i % G) * 960, 960, p + 960);
                std::copy_n(w.data() + (i % G) * 960, 960, p + 1920);
            },
            [&](int i, float *p) { std::copy_n(p, 960, y.data() + i * 960); });
        finite(y);
    }
    Vec attend(int n, int past, const Vec &q, const Vec &keys, const Vec &values) {
        Vec y(n * Q), sums(n * Q), peak(n * A, -1.e20f), den(n * A, 0.f);
        // One task either serves one query or all five sharing its KV head.
        constexpr int per = Preview ? A / B : 1;
        constexpr int tasks_per_token = A / per;
        static_assert(A / B == 5 && E == 128);
        for (int start = 0; start < past + n; start += 16) {
            const int skip = std::max(0, start - past) * tasks_per_token;
            auto pack = [&](int job, float *p, int base, bool chained) {
                int i = job + skip, first = i * per, h = first % A / (A / B),
                    len = std::min(16, past + i / tasks_per_token + 1 - base);
                if (packets)
                    p[-4] = std::bit_cast<float>(chained ? 0x514b56 : 0);
                p[-15] = std::bit_cast<float>(len);
                std::copy_n(peak.data() + first, per, p - 14);
                std::copy_n(den.data() + first, per, p - 14 + per);
                std::copy_n(q.data() + first * E, per * E, p);
                auto k = p + per * E, v = k + 16 * E;
                for (int t = 0; t < len; ++t) {
                    auto offset = size_t(base + t) * KV + h * E;
                    std::copy_n(keys.data() + offset, E, k + t * E);
                    std::copy_n(values.data() + offset, E, v + t * E);
                }
                std::fill(k + len * E, k + 16 * E, 0.f);
                std::fill(v + len * E, v + 16 * E, 0.f);
                std::copy_n(sums.data() + first * E, per * E, v + 16 * E);
            };
            auto unpack = [&](int job, float *p) {
                for (int a = 0; a < per; ++a, p += 272) {
                    int i = (job + skip) * per + a;
                    peak[i] = p[0];
                    den[i] = p[1];
                    std::copy_n(p + 16, E, sums.data() + i * E);
                    std::copy_n(p + 144, E, y.data() + i * E);
                }
            };
            if (packets && n == 1 && start + 48 < past + 1) {
                // Four ordered 16-key packets traverse each of eight tiles.
                // Only the last packet returns a value to the model.
                for (int j = 0; j < 4; ++j)
                    for (int h = 0; h < B; ++h) {
                        auto p = stream->src + (j * 32 + h) * ni;
                        p[0] = std::bit_cast<float>(8);
                        pack(h, p + 16, start + 16 * j, j != 0);
                    }
                stream->active_lanes = B;
                stream->run(8);
                ++attention_calls;
                start += 48;
                for (int h = 0; h < B; ++h)
                    unpack(h, stream->dst + (96 + h) * no);
            } else {
                tasks(
                    Preview ? 8 : 7, n * tasks_per_token - skip,
                    [&](int job, float *p) { pack(job, p, start, false); }, unpack);
            }
        }
        finite(y);
        return y;
    }
};
} // namespace nano
