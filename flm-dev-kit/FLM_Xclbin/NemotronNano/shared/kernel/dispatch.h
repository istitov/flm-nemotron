// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
// Non-matrix packets use the same ping-pong buffers and locks as Q4_1.
// The activation broadcast holds the command. The first 25,600 bytes are
// private scratch after the broadcast completes. Commands start at 26,656.
#pragma once
#define NANO_GROUPED 1
#include "vector.h"
#include "selective.h"
static __attribute__((noinline)) void dispatch(float *y0, float *y1, q41_block_t *w0,
                                               q41_block_t *w1, bf16 *x, bool &first_w,
                                               bool &first_y) {
    auto cmd = reinterpret_cast<const unsigned short *>(x + 13328);
    int parts = cmd[1], rounds = cmd[2], jobs = cmd[3], steps = cmd[4];
    auto packet = reinterpret_cast<float *>(x);
    alignas(64) static float result[3136] __attribute__((section(".data")));
    for (int j = 0; j < jobs; ++j) {
        for (int k = 0; k < parts; ++k) {
            _lock_acquire(3);
            first_w = !first_w;
            auto in = reinterpret_cast<const float *>(first_w ? w0 : w1);
            if (steps == 1 && rounds == 80) {
                // Both halves carry 1024 state and 256 parameter values.
                for (int f = 0; f < 1024; f += 16)
                    put(packet + 1024 * k + f, at(in + f));
                for (int f = 0; f < 256; f += 16)
                    put(packet + 2048 + 256 * k + f, at(in + 1024 + f));
            } else {
                for (int f = 0; f < 1280; f += 16)
                    put(packet + 1280 * k + f, at(in + f));
            }
            _lock_release(2);
        }
        if (steps) {
            state_op(steps, packet, result);
        } else
            vector_op(packet, result);
        for (int r = 0; r < rounds; ++r) {
            _lock_acquire(4);
            first_y = !first_y;
            auto out = first_y ? y0 : y1;
            int idx = r;
            if (steps == 1 && rounds == 80)
                idx = r < 32 ? r : (r < 40 ? 64 : (r < 72 ? r - 8 : 64));
            put(out, at(result + idx * 32));
            put(out + 16, at(result + idx * 32 + 16));
            _lock_release(5);
        }
    }
}
