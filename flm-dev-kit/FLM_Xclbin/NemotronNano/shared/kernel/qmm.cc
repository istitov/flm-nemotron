// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
// Nano projection kernel using FLM's Q4_1 group MAC and head DMA routing.
#include <aie_api/aie.hpp>
#include "common.h"
#include "q4_core.h"
#include "dispatch.h"

// Activation packet: 12544 bf16 values, 392 pairs of high and residual
// group sums, 2 uint16 loop counts, then reserved zero padding to 13376.
extern "C" void qmm(float* y0, float* y1, q41_block_t* w0, q41_block_t* w1, bf16* x) {
    static bool first_y __attribute__((section(".data"))) = false;
    static bool first_w __attribute__((section(".data"))) = false;
    _lock_acquire(1);
    const auto* meta=reinterpret_cast<const unsigned short*>(x+13328);
    if (meta[0]==0) {
        dispatch(y0,y1,w0,w1,x,first_w,first_y);
        _lock_release(0);
        return;
    }
    int blocks=meta[0];
    int rounds=meta[1];
    // Form the Q4_1 group reductions here, leaving only BF16 packing to the host.
    for(int g=0;g<blocks*8;++g) {
        aie::accum<accfloat,32> a;
        a.from_vector(aie::load_v<32>(x+32*g));
        float sum=aie::reduce_add(a.to_vector<float>());
        bf16 high=bf16(sum);
        x[12544+2*g]=high;
        x[12544+2*g+1]=bf16(aie::sub(aie::broadcast<float,16>(sum),aie::broadcast<float,16>(float(high))).get(0));
    }
    for(int row=0; row<rounds; ++row) {
        alignas(aie::vector_decl_align) float acc[32];
        qmm_accum_t tmp;
        _QMM_zero(tmp,acc);
        for(int k=0;k<blocks;k++) {
            _lock_acquire(3);
            first_w=!first_w;
            _QMM_x_bf16<32,256>(tmp,acc,x+k*256,first_w?w0:w1,x+12544+k*16);
            _lock_release(2);
        }
        _QMM_finalize(acc,tmp);
        _lock_acquire(4);
        first_y=!first_y;
        float* output=first_y?y0:y1;
        aie::store_v(output,aie::load_v<16>(acc));
        aie::store_v(output+16,aie::load_v<16>(acc+16));
        _lock_release(5);
    }
    _lock_release(0);
}
