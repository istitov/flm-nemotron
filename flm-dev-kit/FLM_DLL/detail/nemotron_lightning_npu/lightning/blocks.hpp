// SPDX-License-Identifier: MIT
// Nemotron-H base graph. The three block types have distinct state.
// The 14th BF16 source shard is an MTP draft and is outside this Q4NX.
#pragma once
#include "device.hpp"
#include "exp.hpp"
#include "projection.hpp"

namespace flm::nemotron::lt {
struct LayerState {
    Vec conv, state;
    Vec keys, values;
};
struct Context {
    std::array<LayerState, layers.size()> layer;
    int seen = 0;
};

// Pairwise reductions keep long normalization rows in FP32 without a
// 2688-element dependency chain. Maintain eight independent partial sums.
template <bool square>
inline float sum(const float *x, int n) {
    auto term = [](float v) { return square ? v * v : v; };
    if (n > 128) {
        const int half = (n / 2) & ~7;
        return sum<square>(x, half) + sum<square>(x + half, n - half);
    }
    int i = 0;
    float s = 0;
    if (n >= 8) {
        float a[8] = {};
        for (; i + 8 <= n; i += 8)
            for (int j = 0; j < 8; ++j)
                a[j] += term(x[i + j]);
        s = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
    }
    for (; i < n; ++i)
        s += term(x[i]);
    return s;
}

inline Vec norm(View x, View gain, int size = width) {
    require(!x.empty() && size > 0 && !gain.empty() && gain.size() % size == 0 &&
            x.size() % gain.size() == 0, "Invalid Lightning normalization");
    Vec y(x.size());
    const int rows = int(x.size() / size);
#pragma omp parallel for schedule(static) if(rows >= 32)
    for (int i = 0; i < rows; ++i) {
        auto *v = x.data() + i * size;
        auto *g = gain.data() + (i * size) % gain.size();
        float denom = std::sqrt(sum<true>(v, size) / size + 1e-5f);
        for (int j = 0; j < size; ++j)
            y[i * size + j] = (v[j] / denom) * g[j];
    }
    return y;
}

inline float softplus(float a) {
    // Round the logarithm to FP32 before adding the positive part. The
    // single-precision log1p differs across the two supported C libraries.
    const float decay = std::exp(-std::abs(a));
    const float tail = static_cast<float>(std::log1p(static_cast<double>(decay)));
    return std::max(a, 0.0f) + tail;
}
inline float sigmoid(float a) { return vector_exp(-softplus(-a)); }

// Two KV heads, each shared by 16 query heads of width 128. Keep cached
// rows token-major, so an incremental step only appends two vectors.
inline Vec attention(LayerState &s, View q, View k, View v, int past, int n) {
    require(s.keys.size() == size_t(past) * 256 && s.keys.size() == s.values.size() &&
            q.size() == size_t(n) * inner && k.size() == size_t(n) * 256 &&
            v.size() == k.size(), "Invalid Lightning attention cache");
    s.keys.insert(s.keys.end(), k.begin(), k.end());
    s.values.insert(s.values.end(), v.begin(), v.end());
    const int time = past + n, queries = n * 16;
    constexpr int stride = 16 * 128;
    Vec y(q.size()), block(n * stride), scores(size_t(queries) * time);
    for (int g = 0; g < 2; ++g) {
        for (int i = 0; i < n; ++i)
            std::copy_n(q.data() + i * inner + g * stride, stride, block.data() + i * stride);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, queries, time, 128, 1, block.data(),
                    128, s.keys.data() + g * 128, 256, 0, scores.data(), time);
#pragma omp parallel for schedule(static) if(queries >= 128)
        for (int i = 0; i < queries; ++i) {
            float *row = scores.data() + size_t(i) * time;
            const int count = past + i / 16 + 1;
            for (int j = 0; j < count; ++j)
                row[j] *= 0.08838834764831844f;
            float peak = *std::max_element(row, row + count);
            for (int j = 0; j < count; ++j)
                row[j] = vector_exp(row[j] - peak);
            std::fill(row + count, row + time, 0.0f);
            float total = sum<false>(row, time);
            for (int j = 0; j < count; ++j)
                row[j] /= total;
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, queries, 128, time, 1,
                    scores.data(), time, s.values.data() + g * 128, 256, 0, block.data(), 128);
        for (int i = 0; i < n; ++i)
            std::copy_n(block.data() + i * stride, stride, y.data() + i * inner + g * stride);
    }
    finite(y);
    return y;
}

class Graph {
    Checkpoint &weights_;
    Projections &ops_;
    std::unique_ptr<Program> scan_, gate_;

    Vec recurrent(const std::string &p, LayerState &s, View z, int n) {
        constexpr int projection = inner + drive + heads;
        auto u = ops_.project(p + "in_proj.weight", z, projection, width);
        const auto &bias = weights_.tensor(p + "dt_bias", {heads});
        const auto &log_a = weights_.tensor(p + "A_log", {heads});
        const auto &d = weights_.tensor(p + "D", {heads});
        const auto &w = weights_.tensor(p + "conv1d.weight", {drive, 1, 4});
        const auto &b = weights_.tensor(p + "conv1d.bias", {drive});
        if (s.conv.empty()) {
            s.conv.resize(3 * drive);
            s.state.resize(inner * order);
        }
        Vec series((n + 3) * drive), act(n * drive), alpha(n * heads), dt(n * heads);
        std::copy(s.conv.begin(), s.conv.end(), series.begin());
        for (int i = 0; i < n; ++i) {
            const float *row = u.data() + i * projection + inner;
            std::copy_n(row, drive, series.data() + (i + 3) * drive);
            for (int h = 0; h < heads; ++h) {
                auto k = i * heads + h;
                dt[k] = softplus(row[drive + h] + bias[h]);
                alpha[k] = vector_exp(-vector_exp(log_a[h]) * dt[k]);
            }
        }
        std::copy_n(series.data() + n * drive, 3 * drive, s.conv.data());
#pragma omp parallel for schedule(static) if(n >= 4)
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < drive; ++j) {
                float v = 0;
                for (int k = 0; k < 4; ++k)
                    v += series[(i + k) * drive + j] * w[j * 4 + k];
                v += b[j];
                act[i * drive + j] = v * sigmoid(v);
            }
        }
        auto y = weights_.profile.time(Profile::scan, [&] {
            return scan_ ? device_scan(*scan_, s.state, act, alpha, dt, d, n)
                         : host_scan(s.state, act, alpha, dt, d, n);
        });
#pragma omp parallel for schedule(static) if(n >= 4)
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < inner; ++j) {
                float a = u[i * projection + j];
                y[i * inner + j] = y[i * inner + j] * a * sigmoid(a);
            }
        return ops_.project(p + "out_proj.weight",
                            norm(y, weights_.tensor(p + "norm.weight", {inner}), 512), width, inner);
    }

    Vec attend(const std::string &p, LayerState &s, View z, int past, int n) {
        auto q = ops_.project(p + "q_proj.weight", z, inner, width);
        auto k = ops_.project(p + "k_proj.weight", z, 256, width);
        auto v = ops_.project(p + "v_proj.weight", z, 256, width);
        return ops_.project(p + "o_proj.weight", attention(s, q, k, v, past, n), width, inner);
    }

    Vec mlp(const std::string &p, View x, std::span<uint8_t> up = {}, std::span<uint8_t> down = {}) {
        const bool routed = !up.empty();
        require(routed == !down.empty(), "Incomplete routed pair");
        const int hidden = routed ? 1856 : 3712;
        auto y = ops_.project(p + "up_proj.weight", x, hidden, width, up);
        for (float &v : y)
            v = v > 0 ? v * v : 0;
        return ops_.project(p + "down_proj.weight", y, width, hidden, down);
    }

    // Each state transition and projection keeps the original 256-row
    // boundaries. Only the list of rows using an expert spans more chunks.
    template<class Compute>
    static Vec chunks(View input, int rows, Compute compute) {
        constexpr int step = 256;
        require(rows > 0 && rows <= int(expert_window) && input.size() == size_t(rows) * width,
                "Invalid Lightning row group");
        if (rows <= step)
            return compute(input, 0, rows);
        Vec output;
        output.reserve(input.size());
        for (int first = 0; first < rows; first += step) {
            const int count = std::min(rows - first, step);
            auto value = compute(input.subspan(first * width, count * width), first, count);
            require(value.size() == size_t(count) * width, "Invalid Lightning output group");
            output.insert(output.end(), value.begin(), value.end());
        }
        return output;
    }

    Vec mix(const std::string &p, View z, int n) {
        const auto &gate = weights_.tensor(p + "gate.weight", {experts, width});
        const auto &bias = weights_.tensor(p + "gate.e_score_correction_bias", {experts}, true);
        auto routes = weights_.profile.time(Profile::router, [&] {
            std::vector<Route> all;
            all.reserve(n);
            for (int first = 0; first < n; first += 256) {
                const int count = std::min(n - first, 256);
                auto section = z.subspan(first * width, count * width);
                auto r = gate_ ? device_route(*gate_, section, gate, bias, count)
                               : host_route(section, gate, bias, count);
                all.insert(all.end(), r.begin(), r.end());
            }
            return all;
        });
        // Group rows by expert for I/O. Scatter to top-k slots and sum in
        // routing order, independently of the order in which experts ran.
        std::array<std::vector<int>, experts> rows;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < top; ++j)
                rows[routes[i].id[j]].push_back(i * top + j);
        // Use the previous token's cached matrices before a miss can
        // evict them. Keep the sum below in the original routing order.
        auto key = [&](int e) { return p + "experts." + std::to_string(e) + "."; };
        std::vector<int> active;
        for (int e = 0; e < experts; ++e)
            if (!rows[e].empty())
                active.push_back(e);
        // Cache preference only. The scatter and top-k sum below
        // always preserve the original token and routing order.
        if (n > 1)
            std::sort(active.begin(), active.end(), [&](int a, int b) {
                const int x = rows[a].back(), y = rows[b].back();
                return x / top != y / top ? x / top < y / top : x > y;
            });
        Vec slots(n * top * width);
        auto evaluate_routed = [&] {
            weights_.visit(p + "experts.", active, [&](int e, auto up, auto down) {
                const auto &indices = rows[e];
                Vec batch(indices.size() * width);
                for (size_t j = 0; j < indices.size(); ++j)
                    std::copy_n(z.data() + indices[j] / top * width, width, batch.data() + j * width);
                auto value = chunks(batch, int(indices.size()), [&](View rows, int, int) {
                    return mlp(key(e), rows, up, down);
                });
                for (size_t j = 0; j < indices.size(); ++j)
                    std::copy_n(value.data() + j * width, width, slots.data() + indices[j] * width);
            });
        };
        // The shared MLP depends on z, independently of the selected
        // experts. Leave every device call on the owning thread. The
        // worker only reads expert pairs and writes the routed slots.
        std::future<void> routed;
        if (ops_.cpu_experts() && n >= 8) {
            // Complete lazy file reads before the worker owns the
            // checkpoint's I/O counters and its single read queue.
            ops_.prepare_fixed(p + "shared_experts.up_proj.weight", 3712, width);
            ops_.prepare_fixed(p + "shared_experts.down_proj.weight", width, 3712);
            routed = std::async(std::launch::async, evaluate_routed);
        } else {
            evaluate_routed();
        }
        auto shared = chunks(z, n, [&](View rows, int, int) {
            return mlp(p + "shared_experts.", rows);
        });
        if (routed.valid())
            routed.get();
        for (int i = 0; i < n; ++i)
            for (int col = 0; col < width; ++col) {
                float v = 0;
                for (int j = 0; j < top; ++j)
                    v = std::fma(routes[i].weight[j], slots[(i * top + j) * width + col], v);
                shared[i * width + col] += v;
            }
        return shared;
    }

  public:
    Graph(Checkpoint &weights, Projections &ops, const Options &o, bool use_npu)
        : weights_(weights), ops_(ops) {
        if (use_npu) {
            scan_ = std::make_unique<Program>(o, false);
            gate_ = std::make_unique<Program>(o, true);
        }
    }
    uint64_t scans() const { return scan_ ? scan_->calls : 0; }
    uint64_t gates() const { return gate_ ? gate_->calls : 0; }

    Vec run(Context &ctx, std::span<const int> ids, bool last) {
        require(!ids.empty() && ids.size() <= expert_window, "Invalid Lightning chunk");
        auto x = weights_.embeddings(ids);
        const int n = int(ids.size());
        for (size_t i = 0; i < layers.size(); ++i) {
            auto prefix = stem(i);
            auto z = norm(x, weights_.tensor(prefix + "norm.weight", {width}));
            auto p = prefix + "mixer.";
            Vec y;
            switch (layers[i]) {
            case 'M':
                y = chunks(z, n, [&](View rows, int, int count) {
                    return recurrent(p, ctx.layer[i], rows, count);
                });
                break;
            case 'A':
                y = chunks(z, n, [&](View rows, int first, int count) {
                    return attend(p, ctx.layer[i], rows, ctx.seen + first, count);
                });
                break;
            case '-': y = mix(p, z, n); break;
            default: throw std::logic_error("Unknown Lightning layer");
            }
            require(x.size() == y.size(), "Invalid residual size");
            for (size_t j = 0; j < x.size(); ++j)
                x[j] += y[j];
            finite(x);
        }
        ctx.seen += n;
        if (!last)
            return {};
        return ops_.scores(norm(View(x).last(width),
                                weights_.tensor("backbone.norm_f.weight", {width})));
    }
};
} // namespace flm::nemotron::lt
