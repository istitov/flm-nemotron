// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
// Batched S2MM layout adapted from AMD FastFlowLM's LM head and Nano Q4_1.
#pragma once
#include "gemv.hpp"
#include <algorithm>
#include <array>

namespace flm::nemotron::pair_input {
// Deduplicate transactions by padded geometry. Shared up and attention
// query use the same transaction, with different logical row counts.
struct Shape {
    uint32_t m, k, batch;
};
inline constexpr std::array<Shape, 5> shapes{{
    {11264, 2816, 4}, {4096, 2816, 4}, {1024, 2816, 4},
    {3072, 4096, 3}, {3072, 3840, 3},
}};
inline constexpr const Shape *select(int m, int k) {
    if (k == 2688) {
        if (m == 10304) return &shapes[0];
        if (m == 3712 || m == 4096) return &shapes[1];
        if (m == 256) return &shapes[2];
    }
    if (m == 2688 && k == 4096) return &shapes[3];
    if (m == 2688 && k == 3712) return &shapes[4];
    return nullptr;
}

static_assert(nano::gemv::Packet == 13376 && sizeof(float) == 4 && sizeof(bf16) == 2);
static_assert([] {
    for (auto [m, k, batch] : shapes)
        if (!m || m % 1024 || !k || k % 256 || batch < 2 || batch > 4 ||
            k * batch > 12544 || 12544 + k / 256 * 16 * batch > 13328)
            return false;
    return true;
}());

// Use the regular X and W routes. Each 128-word result from a column
// lands in a separate padded plane of the output BO.
inline void program(npu_sequence *seq, const Shape &shape) {
    const auto [padded_m, padded_k, batch] = shape;
    const uint32_t per_col = 128 * padded_k * 5 / 8 / sizeof(bf16);
    const uint32_t stream = per_col / 2;
    const uint32_t rounds = padded_m / 1024;
    const uint32_t ahead = std::min(rounds, 3u);
    const npu_tiles tiles[] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    seq->clear_cmds();
    seq->npu_dma_memcpy_nd(2, 2, MM2S, IT0, bd_0, it_channel_0, {0, 0, 0, 0},
                           {1, 1, 1, nano::gemv::Packet}, {0, 0, 0, 1}, 0, 0, false, aggressive_cache);
    for (uint32_t r = 0; r < rounds; ++r) {
        const int offset = (r % (ahead + 1)) * 3;
        for (uint32_t col = 0; col < 8; ++col) {
            const auto tile = tiles[col];
            const uint32_t y = r * 1024 + col * 128, w = (r * 8 + col) * per_col;
            seq->npu_dma_memcpy_nd(4, 0, S2MM, tile, npu_bd_id(bd_1 + offset), it_channel_0,
                                   {0, 0, 0, y}, {1, 1, batch, 128}, {0, 0, padded_m, 1},
                                   -1, 0, true, aggressive_cache);
            seq->npu_dma_memcpy_nd(2, 1, MM2S, tile, npu_bd_id(bd_2 + offset), it_channel_1,
                                   {0, 0, 0, w}, {1, 1, 1, stream}, {0, 0, 0, 1},
                                   -1, 0, false, aggressive_cache);
            seq->npu_dma_memcpy_nd(2, 1, MM2S, tile, npu_bd_id(bd_3 + offset), it_channel_0,
                                   {0, 0, 0, w + stream}, {1, 1, 1, stream}, {0, 0, 0, 1},
                                   col == 0 ? 1 : -1, 0, false, aggressive_cache);
            if (r >= ahead) seq->npu_dma_wait(tile, S2MM, it_channel_0);
        }
    }
    for (auto tile : tiles)
        for (uint32_t i = 0; i < ahead; ++i) seq->npu_dma_wait(tile, S2MM, it_channel_0);
    seq->cmds2seq();
}

class Plan {
    nano::gemv::Device &dev_;
    const Shape shape_;
    npu_app app_;
    buffer<bf16> x_;
    buffer<float> y_;
    // A cached command binds the weight BO too. The fixed slots live longer
    // than this object, and each keeps its own immutable Q4_1 allocation.
    std::map<const nano::gemv::Projection *, nano::FixedRun> handles_;

  public:
    Plan(nano::gemv::Device &dev, Shape shape)
        : dev_(dev), shape_(shape), app_(dev.owner->create_app()),
          x_(app_.create_bo_buffer<bf16>(nano::gemv::Packet)),
          y_(app_.create_bo_buffer<float>(shape.batch * shape.m)) {
        program(app_.seq(), shape_);
        nano::bind_control(app_);
    }
    void run(nano::gemv::Projection &slot, const float *in, float *out, size_t count) {
        const auto [padded_m, padded_k, batch] = shape_;
        const auto *selected = select(slot.rows, slot.cols);
        nano::check(&slot.dev == &dev_ && selected && selected->batch == batch &&
                        slot.plan.m == int(padded_m) && slot.plan.k == int(padded_k) &&
                        count >= 2 && count <= batch && !dev_.compensate,
                    "Unexpected batched Lightning projection");
        auto start = nano::Clock::now();
        nano::timing::Span timer(start, "batched_projection", slot.rows, slot.cols);
        // Unused columns and entire unused rows must stay zero for a tail.
        x_.memset(0);
        for (size_t j = 0; j < count; ++j)
            for (int i = 0; i < slot.cols; ++i)
                x_[j * padded_k + i] = bf16(in[j * slot.cols + i]);
        const uint16_t meta[] = {uint16_t(padded_k / 256), uint16_t(padded_m / 1024), uint16_t(batch)};
        std::memcpy(static_cast<void *>(x_.data() + 13328), meta, sizeof(meta));
        timer.at(1);
        x_.sync_to_device();
        timer.at(2);
        auto &&h = handles_[&slot].bind(app_, y_, slot.w, x_);
        timer.at(3);
        h.start();
        timer.at(4);
        nano::check(nano::completed(h), "NPU batched Lightning projection failed");
        timer.at(5);
        y_.sync_from_device();
        timer.at(6);
        for (size_t j = 0; j < count; ++j)
            std::copy_n(y_.data() + j * padded_m, slot.rows, out + j * slot.rows);
        ++dev_.calls;
        dev_.input_bytes += nano::gemv::Packet * sizeof(bf16);
        dev_.output_bytes += batch * padded_m * sizeof(float);
        dev_.weight_bytes += size_t(padded_m) * padded_k * 5 / 8;
        timer.finish();
        dev_.elapsed += nano::seconds(start);
    }
};
} // namespace flm::nemotron::pair_input
