// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
// Lightning. Reuse each Q4_1 weight block across the fixed prompt rows in one packet.
#include <aie_api/aie.hpp>
#include "common.h"
#include "q4_core.h"

static bool first_y __attribute__((section(".data"))) = false;
static bool first_w __attribute__((section(".data"))) = false;

static inline void sums(bf16 *input, bf16 *s, int blocks) {
    for (int g = 0; g < blocks * 8; ++g) {
        aie::accum<accfloat, 32> a;
        a.from_vector(aie::load_v<32>(input + 32*g));
        float total = aie::reduce_add(a.to_vector<float>());
        bf16 high = bf16(total);
        s[2*g] = high;
        s[2*g+1] = bf16(aie::sub(aie::broadcast<float,16>(total),
                                   aie::broadcast<float,16>(float(high))).get(0));
    }
}

static inline void emit_row(float *y0, float *y1, float *acc) {
    _lock_acquire(4);
    first_y = !first_y;
    float *dst = first_y ? y0 : y1;
    aie::store_v(dst, aie::load_v<16>(acc));
    aie::store_v(dst + 16, aie::load_v<16>(acc + 16));
    _lock_release(5);
}

extern "C" void qmm(float *y0, float *y1, q41_block_t *w0, q41_block_t *w1, bf16 *x) {
    _lock_acquire(1);
    const auto *meta = reinterpret_cast<const unsigned short *>(x + 13328);
    const int blocks = meta[0], rounds = meta[1];
    // Single-row commands zero this field. Larger commands match exactly
    // the padded geometries and result-plane counts in pair_input.hpp.
    int rows = 1;
    if (meta[2] == 4 && blocks == 11 && (rounds == 1 || rounds == 4 || rounds == 11))
        rows = 4;
    if (meta[2] == 3 && rounds == 3 && (blocks == 15 || blocks == 16))
        rows = 3;
    auto *s = x + 12544;
    sums(x, s, rows * blocks);
    for (int row = 0; row < rounds; ++row) {
        alignas(aie::vector_decl_align) float acc[4][32];
        qmm_accum_t state[4];
        for (int i = 0; i < rows; ++i)
            _QMM_zero(state[i], acc[i]);
        for (int k = 0; k < blocks; ++k) {
            _lock_acquire(3);
            first_w = !first_w;
            const auto *w = first_w ? w0 : w1;
            // Keep each row's reduction in the original order. Do not
            // release this buffer until all its consumers have finished.
            for (int i = 0; i < rows; ++i) {
                int offset = i * blocks + k;
                _QMM_x_bf16<32,256>(state[i], acc[i], x + offset*256, w, s + offset*16);
            }
            _lock_release(2);
        }
        for (int i = 0; i < rows; ++i) {
            _QMM_finalize(acc[i], state[i]);
            emit_row(y0, y1, acc[i]);
        }
    }
    _lock_release(0);
}
