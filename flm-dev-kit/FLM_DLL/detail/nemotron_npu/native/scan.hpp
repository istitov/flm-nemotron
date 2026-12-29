// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
#include "recurrent.hpp"
// XDNA 2 selective scan with caller-owned state. A null device selects the CPU control.
#pragma once
#include "timing.hpp"
#include "npu_utils/flm_runtime.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace nano {
using Vec = std::vector<float>;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
inline void check(bool ok, const std::string &msg) {
    if (!ok)
        throw std::runtime_error(msg);
}
inline void finite(const Vec &v) {
    if (!prefill::all_finite(v.data(), v.size()))
        throw std::runtime_error("nonfinite tensor");
}
inline double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}
constexpr int H = 96, W = 80, K = 128, G = 8, I = H * W, C = I + 2 * G * K, S = H * W * K;
constexpr int Lanes = 16, Pa = 288, Slice = K * Lanes, Jobs = I / Lanes;

struct Xdna;
struct Retained {
    virtual ~Retained() = default;
    virtual void read(Vec &state) = 0;
};
struct PacketEngine {
    bool keep = false;
    virtual Vec step(Xdna &, const Vec &, const Vec &, const Vec &, const Vec &, const Vec &,
                     std::shared_ptr<Retained> &) = 0;
    virtual ~PacketEngine() = default;
    virtual void run(Xdna &path, int op, int slots) = 0;
};

// State is head-major, then groups of 16 lanes, then state dimension.
// The same representation crosses the CPU / NPU boundary without repacking.
struct Xdna {
    int steps = 0, ni = 0, no = 0;
    float *src = nullptr, *dst = nullptr;
    uint64_t calls = 0, input_bytes = 0, output_bytes = 0;
    double device_seconds = 0;
    PacketEngine *packets = nullptr;
    int slots = 0, active_lanes = 0;
    Vec storage_in, storage_out;
    explicit Xdna(PacketEngine &engine, int count) : packets(&engine), slots(count) {
        check(slots == 32 || slots == 128 || slots == Jobs, "bad shared capacity");
        steps = slots == Jobs ? 8 : 1;
        ni = slots == Jobs ? Slice + Pa * steps : 6288;
        no = slots == Jobs ? Slice + Lanes * steps : 3136;
        storage_in.resize(ni * slots);
        storage_out.resize(no * slots);
        src = storage_in.data();
        dst = storage_out.data();
    }
    void run(int op = 0) {
        packets->run(*this, op, slots);
    }
};

// xbc is [tokens,9728]. dt and alpha are [tokens,96] after softplus and exp.
inline Vec selective(Xdna *dev, int tokens, const Vec &xbc, const Vec &alpha, const Vec &dt,
                     const Vec &d, Vec &state) {
    check(tokens > 0 && xbc.size() == size_t(tokens) * C && dt.size() == size_t(tokens) * H &&
              alpha.size() == dt.size() && d.size() == H && state.size() == S,
          "scan input geometry");
    Vec y(size_t(tokens) * I);
    if (!dev) {
        static_assert(H == 96 && W == 80 && K == 128 && G == 8 && Lanes == 16);
        prefill::recurrent(tokens, xbc.data(), alpha.data(), dt.data(), d.data(), state.data(), y.data());
        return y;
    }
    if (dev->packets) {
        dev->steps = tokens == 1 ? 1 : 8;
        dev->ni = Slice + Pa * dev->steps;
        dev->no = Slice + Lanes * dev->steps;
    }
    for (int first = 0; first < tokens; first += dev->steps) {
        int n = std::min(tokens - first, dev->steps);
#pragma omp parallel for schedule(static)
        for (int job = 0; job < Jobs; ++job) {
            int head = job / (W / Lanes), group = head / (H / G);
            float *prior = dev->src + job * dev->ni;
            const float *prev = first ? dev->dst + job * dev->no : state.data() + job * Slice;
            std::copy_n(prev, Slice, prior);
            for (int t = 0; t < dev->steps; ++t) {
                float *p = prior + Slice + t * Pa;
                if (t >= n) {
                    std::fill_n(p, Pa, 0.f);
                    p[16] = 1.f;
                    continue;
                }
                const float *block = xbc.data() + size_t(first + t) * C;
                std::copy_n(block + job * Lanes, Lanes, p);
                p[16] = alpha[(first + t) * H + head];
                p[17] = dt[(first + t) * H + head];
                p[18] = d[head];
                std::fill(p + 19, p + 32, 0.f);
                if (dev->packets && dev->steps == 1)
                    p[19] = 1.f;
                std::copy_n(block + I + group * K, K, p + 32);
                std::copy_n(block + I + (group + G) * K, K, p + 32 + K);
            }
        }
        dev->run();
#pragma omp parallel for schedule(static)
        for (int job = 0; job < Jobs; ++job) {
            const float *next = dev->dst + job * dev->no;
            if (first + n == tokens)
                std::copy_n(next, Slice, state.data() + job * Slice);
            for (int t = 0; t < n; ++t)
                std::copy_n(next + Slice + t * Lanes, Lanes,
                            y.data() + size_t(first + t) * I + job * Lanes);
        }
    }
    return y;
}
} // namespace nano
