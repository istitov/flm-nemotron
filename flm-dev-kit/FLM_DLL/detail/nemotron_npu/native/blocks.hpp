// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
#include "attention.hpp"
// Batch one, causal, unpadded FP32 host control and hybrid XDNA 2 execution.
#pragma once
#include "weights.hpp"
#include "vector_ops.hpp"
namespace nano {
struct State {
    Vec conv, ssm, keys, values;
    std::shared_ptr<Retained> resident;
    void materialize(Xdna *dev) {
        if (resident) {
            check(dev && dev->packets, "missing owner of state");
            resident->read(ssm);
            dev->output_bytes += S * sizeof(float);
            resident.reset();
        }
    }
};
struct Cache {
    std::array<State, pattern.size()> layers;
    int seen = 0;
};
inline float silu(float x) { return x / (1.f + std::exp(-x)); }
inline float softplus(float x) { return std::max(x, 0.f) + std::log1p(std::exp(-std::abs(x))); }
inline Vec project(int n, const Vec &x, const Linear &m) {
    check(m.cols > 0 && m.rows > 0 && x.size() == size_t(n) * m.cols, "linear geometry");
    if (m.batch && n >= m.threshold) {
        Vec y(size_t(n) * m.rows);
        m.batch(n, x.data(), y.data());
        finite(y);
        return y;
    }
    check(bool(m.dot), "missing XDNA projection");
    Vec y(size_t(n) * m.rows);
    for (int t = 0; t < n; ++t)
        m.dot(x.data() + size_t(t) * m.cols, y.data() + size_t(t) * m.rows);
    finite(y);
    return y;
}
inline Vec norm(int n, const Vec &x, const Vec &weight, int groups = 1) {
    int dim = weight.size() / groups;
    check(size_t(n) * groups * dim == x.size(), "norm shape");
    Vec out(x.size());
#pragma omp parallel for schedule(static) if (n * groups >= 16)
    for (int j = 0; j < n * groups; ++j) {
        size_t off = size_t(j) * dim;
        const float *w = weight.data() + (j % groups) * dim;
        double sq = 0;
#pragma omp simd reduction(+ : sq)
        for (int i = 0; i < dim; ++i)
            sq += double(x[off + i]) * x[off + i];
        float inv = float(1. / std::sqrt(sq / dim + 1.e-5));
        for (int i = 0; i < dim; ++i)
            out[off + i] = x[off + i] * inv * w[i];
    }
    return out;
}

inline Vec mixer(Xdna *dev, int n, const Vec &x, const Block &layer, State &live, Aux *aux) {
    auto u = project(n, x, layer.first);
    if (live.conv.empty())
        live.conv.assign(3 * C, 0.f);
    if (live.ssm.empty())
        live.ssm.assign(S, 0.f);
    check(live.conv.size() == 3 * C && u.size() == size_t(n) * P, "mixer shape");
    Vec dt(n * H), alpha(n * H), xbc(n * C);
    auto raw = [&](int t) { return t < 0 ? live.conv.data() + (t + 3) * C : u.data() + t * P + I; };
    if (aux)
        aux->conv(n, layer, raw, xbc, dt, alpha);
    else {
#pragma omp parallel for schedule(static) if (n >= 8)
        for (int t = 0; t < n; ++t) {
            const float *a = raw(t - 3), *b = raw(t - 2), *c = raw(t - 1), *e = raw(t);
            const float *k = layer.conv.data();
            for (int i = 0; i < C; ++i) {
                float v = a[i] * k[i] + b[i] * k[C + i] + c[i] * k[2 * C + i] + e[i] * k[3 * C + i];
                xbc[t * C + i] = silu(v + layer.bias[i]);
            }
            for (int h = 0; h < H; ++h) {
                float d = softplus(e[C + h] + layer.delta_bias[h]);
                dt[t * H + h] = d;
                alpha[t * H + h] = std::exp(layer.decay[h] * d);
            }
        }
    }
    for (int j = 0; j < 3; ++j)
        std::copy_n(raw(n - 3 + j), C, live.conv.data() + j * C);
    Vec y;
    if (dev && dev->packets && dev->packets->keep && n == 1) {
        y = dev->packets->step(*dev, xbc, alpha, dt, layer.skip, live.ssm, live.resident);
    } else {
        live.materialize(dev);
        y = selective(dev, n, xbc, alpha, dt, layer.skip, live.ssm);
        finite(live.ssm);
    }
    if (aux) {
        aux->gate(n, y, u, layer.gate_norm);
        return project(n, y, layer.second);
    }
#pragma omp parallel for schedule(static) if (n >= 8)
    for (int t = 0; t < n; ++t)
        for (int i = 0; i < I; ++i)
            y[t * I + i] *= silu(u[t * P + i]);
    return project(n, norm(n, y, layer.gate_norm, G), layer.second);
}
inline Vec mlp(int n, const Vec &x, const Block &layer, Aux *aux) {
    auto u = project(n, x, layer.first);
    if (aux)
        aux->relu(n, u);
    else
        for (auto &v : u)
            v = v > 0 ? v * v : 0.f;
    return project(n, u, layer.second);
}
inline Vec attention(int n, const Vec &x, const Block &layer, State &live, int past, Aux *aux) {
    auto q = project(n, x, layer.first), k = project(n, x, layer.key),
         v = project(n, x, layer.value);
    check(live.keys.size() == size_t(past) * KV && live.values.size() == live.keys.size(),
          "attention cache length");
    live.keys.insert(live.keys.end(), k.begin(), k.end());
    live.values.insert(live.values.end(), v.begin(), v.end());
    if (aux)
        return project(n, aux->attend(n, past, q, live.keys, live.values), layer.second);
    Vec y(n * Q);
    static_assert(A == prefill::Heads && B == prefill::Groups && E == prefill::Width);
    if (n >= 8) {
        prefill::attend(n, past, q.data(), live.keys.data(), live.values.data(), y.data());
    } else {
// Contiguous groups of five queries share a key and a value. Nano has no RoPE.
#pragma omp parallel
    {
        Vec logits(past + n);
#pragma omp for schedule(static)
        for (int i = 0; i < n * A; ++i) {
            int t = i / A, h = i % A, kv = h / (A / B);
            const float *query = q.data() + i * E;
            float peak = -std::numeric_limits<float>::infinity();
            for (int j = 0; j <= past + t; ++j) {
                const float *key = live.keys.data() + size_t(j) * KV + kv * E;
                float dot = 0;
#pragma omp simd reduction(+ : dot)
                for (int l = 0; l < E; ++l)
                    dot += query[l] * key[l];
                logits[j] = dot / std::sqrt(float(E));
                peak = std::max(peak, logits[j]);
            }
            double sum = 0;
            for (int j = 0; j <= past + t; ++j) {
                logits[j] = std::exp(logits[j] - peak);
                sum += logits[j];
            }
            float *out = y.data() + i * E;
            for (int j = 0; j <= past + t; ++j) {
                const float *val = live.values.data() + size_t(j) * KV + kv * E;
                float weight = float(logits[j] / sum);
#pragma omp simd
                for (int l = 0; l < E; ++l)
                    out[l] += weight * val[l];
            }
        }
    }
    }
    return project(n, y, layer.second);
}

inline void apply(Xdna *dev, int idx, const Block &block, Cache &cache, Vec &x, Aux *aux = nullptr,
                  Vec *prepared = nullptr, const Vec *next = nullptr) {
    int n = x.size() / D;
    check(n > 0 && n <= 256 && size_t(n) * D == x.size(), "expected 1..256 tokens");
    Vec z;
    if (prepared && !prepared->empty())
        z.swap(*prepared);
    else
        z = aux ? aux->norm(n, x, block.norm) : norm(n, x, block.norm);
    auto &state = cache.layers.at(idx);
    Vec y;
    switch (pattern.at(idx)) {
    case 'M':
        y = mixer(dev, n, z, block, state, aux);
        break;
    case '-':
        y = mlp(n, z, block, aux);
        break;
    case '*':
        y = attention(n, z, block, state, cache.seen, aux);
        break;
    default:
        throw std::runtime_error("invalid layer");
    }
    check(x.size() == y.size(), "residual shape");
    if (next && aux && prepared)
        aux->residual_norm(x, y, *next, *prepared);
    else if (aux)
        aux->residual(n, x, y);
    else
        for (size_t i = 0; i < x.size(); ++i)
            x[i] += y[i];
    finite(x);
}
} // namespace nano
