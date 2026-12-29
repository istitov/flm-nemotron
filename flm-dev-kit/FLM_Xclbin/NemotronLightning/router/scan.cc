// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
// Lightning 30B layer 1. One packet per gate row for projection, or
// one per token for selection. n_group == topk_group == 1.
#include <aie_api/aie.hpp>
using V = aie::vector<float, 16>;
static inline V splat(float x) {
    return aie::broadcast<float, 16>(x);
}
static inline V mul(V a, V b) {
    return aie::mul(a, b).to_vector<float>();
}
static inline V add(V a, V b) {
    return aie::add(a, b);
}
static inline V sub(V a, V b) {
    return aie::sub(a, b);
}
static inline V load(const float *x) {
    return aie::load_v<16>(x);
}

// Range reduction in base 2. Approximate exp(r/4), then square twice.
static __attribute__((noinline)) V sigmoid(V x) {
    V t = aie::max(splat(-86.f), aie::min(x, mul(splat(-1.f), x)));
    auto k = aie::to_fixed<int>(mul(t, splat(1.44269504089f)), 0);
    V a = aie::to_float(k);
    V r = mul(splat(.25f),
              sub(sub(t, mul(a, splat(.693145751953125f))), mul(a, splat(1.42860676533e-6f))));
    V y = splat(1.f / 720.f);
    y = add(mul(y, r), splat(1.f / 120.f));
    y = add(mul(y, r), splat(1.f / 24.f));
    y = add(mul(y, r), splat(1.f / 6.f));
    y = add(mul(y, r), splat(.5f));
    y = add(mul(y, r), splat(1.f));
    y = add(mul(y, r), splat(1.f));
    y = mul(y, y);
    auto bits = aie::upshift(aie::add(k, aie::broadcast<int, 16>(127)), 23);
    V e = mul(mul(y, y), bits.cast_to<float>());
    // Newton reciprocal on [1,2].
    V z = add(splat(1.f), e);
    V inv = sub(splat(1.375f), mul(splat(.46875f), z));
    for (int i = 0; i < 4; ++i)
        inv = mul(inv, sub(splat(2.f), mul(z, inv)));
    return aie::select(inv, mul(e, inv), aie::lt(x, splat(0.f)));
}

static __attribute__((noinline)) void choose(const float *input, float *out) {
    alignas(64) float raw[128];
    alignas(64) float corrected[128];
    // Center before adding: offsets near 40 can erase small differences
    // between expert probabilities. A common shift preserves their order.
#ifndef LIGHTNING_UNCENTERED
    float anchor = input[128];
    for (int j = 1; j < 128; ++j) {
        if (input[128 + j] > anchor)
            anchor = input[128 + j];
    }
#endif
    for (int j = 0; j < 128; j += 16) {
        auto score = sigmoid(load(input + j));
        aie::store_v(raw + j, score);
        V bias = load(input + 128 + j);
#ifndef LIGHTNING_UNCENTERED
        bias = sub(bias, splat(anchor));
#endif
        aie::store_v(corrected + j, add(score, bias));
    }
    float total = 0.f;
    float cutoff = 0.f;
    for (int i = 0; i < 7; ++i) {
        int winner = 0;
        float best = corrected[0];
        for (int j = 1; j < 128; ++j) {
            if (corrected[j] > best) {
                best = corrected[j];
                winner = j;
            }
        }
        if (i == 6) {
            out[12] = cutoff - best;
            break;
        }
        out[i] = static_cast<float>(winner);
        out[i + 6] = raw[winner];
        total += raw[winner];
        corrected[winner] = -1.e30f;
        cutoff = best;
    }
    // Only the choice uses the correction bias. Normalize the original scores.
    float denom = total + 1.e-20f;
    float inv = aie::inv(denom);
    inv = inv * (2.f - denom * inv);
    for (int i = 6; i < 12; ++i)
        out[i] *= 2.5f * inv;
    out[13] = total;
    out[14] = cutoff;
    out[15] = 1.f;
}
extern "C" void scan(const float *__restrict packet, float *__restrict out) {
    const float *p = packet + 16;
    if (packet[0] == 0.f) {
        V dot = splat(0.f);
        for (int j = 0; j < 2688; j += 16)
            dot = add(dot, mul(load(p + j), load(p + 2688 + j)));
        aie::store_v(out, splat(aie::reduce_add(dot)));
    } else {
        choose(p, out);
    }
}
