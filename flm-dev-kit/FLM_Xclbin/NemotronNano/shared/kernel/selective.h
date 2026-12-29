// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
// XDNA 2 selective scan. Each call processes 16 lanes of one 80-wide head.
// State is stored state-index-major. All external buffers are aligned FP32.
#include <aie_api/aie.hpp>
#ifndef STEPS
#define STEPS 8
#endif
constexpr int K = 128;
constexpr int W = 16;
constexpr int P = 2*K + 2*W;
using vec = aie::vector<float,W>;

static inline __attribute__((always_inline)) vec times(vec a, vec b) {
    return aie::mul(a,b).to_vector<float>();
}
static void state_op(int steps, const float *__restrict in, float *__restrict out) {
    for (int t = 0; t < steps; ++t) {
        const float *packet = in + K*W + t*P;
        const float *prior = t ? out : in;
        vec x = aie::load_v<W>(packet);
        vec alpha = aie::broadcast<float,W>(packet[W]);
        vec dt = aie::broadcast<float,W>(packet[W+1]);
        vec D = aie::broadcast<float,W>(packet[W+2]);
        vec step = times(x,dt);
        vec y = times(x,D);
        const float *B = packet + 2*W;
        const float *C = B + K;
        for (int j=0; j<K; ++j) {
            vec s = aie::load_v<W>(prior + j*W);
            vec gain = aie::broadcast<float,W>(B[j]);
            vec read = aie::broadcast<float,W>(C[j]);
            vec sn = aie::add(times(s,alpha),times(step,gain));
            y = aie::add(y,times(sn,read));
            if (steps==1) {
                vec unity=aie::broadcast<float,W>(packet[19]);
                sn=times(sn,unity);
            }
            aie::store_v(out + j*W,sn);
        }
        aie::store_v(out+K*W+t*W, y);
    }
}

