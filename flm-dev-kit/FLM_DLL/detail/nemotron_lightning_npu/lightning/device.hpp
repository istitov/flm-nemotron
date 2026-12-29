// SPDX-License-Identifier: MIT
// FLM dev kit equivalents of the router and scan kernels. The register
// layout is part of the ABI of the two pinned MLIR-AIE programs.
#pragma once
#include "checkpoint.hpp"
#include <cblas.h>
#include <fstream>
#include <limits>
#include <immintrin.h>
#include "controls.hpp"
#include "streams.hpp"

namespace flm::nemotron::lt {
constexpr int heads = 64, channels = 64, order = 128, groups = 8, drive = 6144;
constexpr int lanes = 16, jobs = inner / lanes, packet = 288, slice = order * lanes, step = 8;
constexpr int scan_in = slice + packet * step, scan_out = slice + lanes * step;
constexpr int gate_in = 16 + 2 * width, gate_out = 16;
struct Route {
    std::array<int, top> id;
    std::array<float, top> weight;
    void validate() const {
        float total = 0;
        for (int i = 0; i < top; ++i) {
            require(id[i] >= 0 && id[i] < experts && weight[i] >= 0 &&
                    std::find(id.begin(), id.begin() + i, id[i]) == id.begin() + i,
                    "Invalid or duplicate Lightning expert");
            total += weight[i];
        }
        require(std::abs(total - 2.5f) <= 5.2e-5f, "Invalid Lightning router weights");
    }
};

class Program {
    size_t input_size_, output_size_;
    npu_xclbin_manager manager_;
    npu_app app_;
    buffer<float> source_, sink_;
    nano::FixedRun fixed_;
    float *out_;

  public:
    float *in;
    uint64_t calls = 0;
    Program(const Options &o, bool router)
        : input_size_(router ? experts * gate_in : jobs * scan_in),
          output_size_(router ? experts * gate_out : jobs * scan_out),
          manager_(npu_device::device_npu2, &o.device, false),
          app_(manager_.register_xclbin((o.assets / (router ? "router.xclbin" :
                    "recurrence.xclbin")).string())->create_app()),
          source_(app_.create_bo_buffer<float>(input_size_)),
          sink_(app_.create_bo_buffer<float>(output_size_)),
          out_(sink_.data()), in(source_.data()) {
        lightning_stream(app_.seq(), router);
        nano::bind_control(app_);
    }
    void zero() { std::fill_n(in, input_size_, 0.0f); }
    const float *run() {
        finite({in, input_size_});
        std::fill_n(out_, output_size_, std::numeric_limits<float>::quiet_NaN());
        source_.sync_to_device();
        sink_.sync_to_device();
        auto &&job = fixed_.bind(app_, source_, sink_);
        job.start();
        require(nano::completed(job), "Lightning NPU program failed");
        sink_.sync_from_device();
        finite({out_, output_size_});
        ++calls;
        return out_;
    }
};

inline std::vector<Route> device_route(Program &p, View x, View gate, View bias, int n) {
    Vec logits(n * experts);
    p.zero();
    for (int e = 0; e < experts; ++e)
        std::copy_n(gate.data() + e * width, width, p.in + e * gate_in + 16 + width);
    for (int i = 0; i < n; ++i) {
        for (int e = 0; e < experts; ++e)
            std::copy_n(x.data() + i * width, width, p.in + e * gate_in + 16);
        auto *out = p.run();
        for (int e = 0; e < experts; ++e) {
            auto *row = out + e * gate_out;
            for (int j = 1; j < gate_out; ++j)
                require(row[j] == row[0], "Incomplete Lightning gate projection");
            logits[i * experts + e] = row[0];
        }
    }
    std::vector<Route> result(n);
    for (int i = 0; i < n; i += experts) {
        int count = std::min(n - i, experts);
        p.zero();
        for (int j = 0; j < experts; ++j) {
            auto *row = p.in + j * gate_in;
            row[0] = 1.0f;
            if (j < count)
                std::copy_n(logits.data() + (i + j) * experts, experts, row + 16);
            std::copy_n(bias.data(), experts, row + 16 + experts);
        }
        auto *out = p.run();
        for (int j = 0; j < count; ++j) {
            const auto *row = out + j * gate_out;
            require(row[15] == 1 && row[12] >= 0 && row[13] > 0, "Invalid Lightning gate");
            auto &r = result[i + j];
            for (int k = 0; k < top; ++k) {
                require(row[k] >= 0 && row[k] < experts && std::floor(row[k]) == row[k],
                        "Invalid Lightning expert ID");
                r.id[k] = int(row[k]);
                r.weight[k] = row[top + k];
            }
            r.validate();
        }
    }
    return result;
}

inline std::vector<Route> host_route(View x, View gate, View bias, int n) {
    Vec logits(n * experts);
    if (n == 1)
        cblas_sgemv(CblasRowMajor, CblasNoTrans, experts, width, 1, gate.data(), width, x.data(),
                    1, 0, logits.data(), 1);
    else
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, experts, width, 1, x.data(), width,
                    gate.data(), width, 0, logits.data(), experts);
    finite(logits);
    std::vector<Route> result(n);
    for (int i = 0; i < n; ++i) {
        std::array<int, experts> sorted;
        std::array<double, experts> raw;
        for (int j = 0; j < experts; ++j) {
            sorted[j] = j;
            raw[j] = 1.0 / (1.0 + std::exp(-double(logits[i * experts + j])));
        }
        std::partial_sort(sorted.begin(), sorted.begin() + top, sorted.end(), [&](int a, int b) {
            const auto u = raw[a] + bias[a], v = raw[b] + bias[b];
            return u != v ? u > v : a < b;
        });
        double sum = 0;
        auto &r = result[i];
        for (int j = 0; j < top; ++j) {
            r.id[j] = sorted[j];
            sum += raw[sorted[j]];
        }
        for (int j = 0; j < top; ++j)
            r.weight[j] = float(2.5 * raw[r.id[j]] / (sum + 1e-20));
        r.validate();
    }
    return result;
}

inline Vec device_scan(Program &p, Vec &state, View act, View alpha, View dt, View d, int n) {
    // Keep the recurrent cache in the program's [job, order, lane] layout
    // across calls. No state lives implicitly on the device between turns.
    Vec y(n * inner);
    for (int first = 0; first < n; first += step) {
        int count = std::min(n - first, step);
        for (int job = 0; job < jobs; ++job) {
            int head = job / (channels / lanes);
            int group = head / (heads / groups);
            float *row = p.in + job * scan_in;
            std::copy_n(state.data() + job * slice, slice, row);
            for (int j = 0; j < step; ++j) {
                float *a = row + slice + j * packet;
                if (j >= count) {
                    std::fill_n(a, packet, 0.0f);
                    a[16] = 1;
                    continue;
                }
                const float *x = act.data() + (first + j) * drive;
                std::copy_n(x + job * lanes, lanes, a);
                a[16] = alpha[(first + j) * heads + head];
                a[17] = dt[(first + j) * heads + head];
                a[18] = d[head];
                std::fill(a + 19, a + 32, 0.0f);
                std::copy_n(x + inner + group * order, order, a + 32);
                std::copy_n(x + inner + (groups + group) * order, order, a + 160);
            }
        }
        const float *out = p.run();
        for (int job = 0; job < jobs; ++job) {
            auto *row = out + job * scan_out;
            std::copy_n(row, slice, state.data() + job * slice);
            for (int j = 0; j < count; ++j)
                std::copy_n(row + slice + j * lanes, lanes,
                            y.data() + (first + j) * inner + job * lanes);
            for (int i = slice + count * lanes; i < scan_out; ++i)
                require(row[i] == 0, "Nonzero Lightning scan padding");
        }
    }
    return y;
}

// Match the reduction tree in NumPy's AVX-512 FP32 einsum.
inline float state_dot(const float *cache, const float *c) {
    __m512 v = _mm512_setzero_ps();
    for (int base = 0; base < order; base += 64)
        for (int i = base + 48; i >= base; i -= 16)
            v = _mm512_fmadd_ps(_mm512_loadu_ps(cache + i), _mm512_loadu_ps(c + i), v);
    return _mm512_reduce_add_ps(v);
}

inline Vec host_scan(Vec &state, View act, View alpha, View dt, View d, int n) {
    Vec y(n * inner);
#pragma omp parallel for schedule(static)
    for (int col = 0; col < inner; ++col) {
        const int head = col / channels, group = head / (heads / groups);
        auto *cache = state.data() + col * order;
        for (int i = 0; i < n; ++i) {
            const float *x = act.data() + i * drive;
            const float *b = x + inner + group * order;
            const float *c = b + groups * order;
            float decay = alpha[i * heads + head], value = dt[i * heads + head] * x[col];
            for (int k = 0; k < order; ++k)
                cache[k] = decay * cache[k] + value * b[k];
            y[i * inner + col] = state_dot(cache, c) + d[head] * x[col];
        }
    }
    finite(state);
    finite(y);
    return y;
}
} // namespace flm::nemotron::lt
