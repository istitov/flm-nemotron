// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
// Recurrent state in an XRT BO across single-token calls. Each group of
// four cores writes two half-states per job. A strided read on each pair of
// cores consumes those exact bytes on the next step. The host sees only
// the parameter and readout planes until a checkpoint or bulk operation.
#pragma once
#include "gemv.hpp"
#include <atomic>

namespace nano::shared {
namespace keep {
constexpr int Half = Slice / 2, Plane = 2 * Jobs * 32, StateWords = 32 * Plane;
constexpr int Words = 40 * Plane;
static_assert(StateWords == S && Words == 480 * 2 * 1280);
inline int offset(int job, int half, int part) {
    int col = (job % 32) / 4, core = job % 4, seq = 2 * (job / 32) + half;
    return part * Plane + col * 30 * 128 + seq * 128 + core * 32;
}
inline void program(npu_sequence *seq) {
    const npu_tiles tiles[] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    seq->clear_cmds();
    seq->npu_dma_memcpy_nd(2, 2, MM2S, IT0, bd_0, it_channel_0, {0, 0, 0, 0},
                           {1, 1, 1, gemv::Packet}, {0, 0, 0, 1}, 0, 0, false, aggressive_cache);
    for (uint32_t i = 0; i < 8; ++i) {
        uint32_t base = i * 30 * 128;
        seq->npu_dma_memcpy_nd(4, 0, S2MM, tiles[i], bd_1, it_channel_0, {0, 0, 0, base},
                               {1, 30, 40, 128}, {0, 128, Plane, 1}, -1, 0, true, aggressive_cache);
        for (uint32_t pair = 0; pair < 2; ++pair) {
            seq->npu_dma_memcpy_nd(4, 1, MM2S, tiles[i], pair ? bd_3 : bd_2,
                                   pair ? it_channel_0 : it_channel_1, {0, 0, 0, base + pair * 64},
                                   {30, 2, 40, 32}, {128, 32, Plane, 1}, i == 0 && pair ? 1 : -1, 0,
                                   false, aggressive_cache);
        }
    }
    for (auto tile : tiles)
        seq->npu_dma_wait(tile, S2MM, it_channel_0);
    seq->cmds2seq();
}

using Store = std::unique_ptr<buffer<float>>;
struct Bank : Retained {
    Store data;
    explicit Bank(Store source) : data(std::move(source)) {}
    void read(Vec &state) override {
        check(state.size() == S, "invalid resident state");
        data->sync_range_from_device_exact(0, StateWords * 4);
        for (int i = 0; i < Jobs; ++i)
            for (int h = 0; h < 2; ++h)
                for (int p = 0; p < 32; ++p)
                    std::copy_n(data->data() + offset(i, h, p), 32,
                                state.data() + i * Slice + h * Half + p * 32);
        finite(state);
    }
};
struct Scan {
    npu_app app;
    buffer<bf16> command;
    Store spare;
    Store allocate() { return std::make_unique<buffer<float>>(app.create_bo_buffer<float>(Words)); }
    explicit Scan(gemv::Device &array)
        : app(array.owner->create_app()), command(app.create_bo_buffer<bf16>(gemv::Packet)) {
        program(app.seq());
        bind_control(app);
        command.memset(0);
        const uint16_t meta[] = {0, 2, 80, 15, 1};
        std::memcpy(static_cast<void *>(command.data() + 13328), meta, sizeof(meta));
        command.sync_to_device();
        spare = allocate();
    }
    Vec step(Xdna &path, const Vec &xbc, const Vec &alpha, const Vec &dt, const Vec &d,
             const Vec &state, std::shared_ptr<Retained> &owner) {
        auto t = Clock::now();
        timing::Span timer(t, "scan", 0, 1);
        check(xbc.size() == C && alpha.size() == H && dt.size() == H && d.size() == H &&
                  state.size() == S,
              "bad resident scan shape");
        bool first = !owner;
        if (first)
            owner = std::make_shared<Bank>(allocate());
        check(owner.use_count() == 1, "aliased resident state");
        auto &data = dynamic_cast<Bank &>(*owner).data;
        auto src = data->data();
        if (first) {
            for (int i = 0; i < Jobs; ++i)
                for (int h = 0; h < 2; ++h)
                    for (int p = 0; p < 32; ++p)
                        std::copy_n(state.data() + i * Slice + h * Half + p * 32, 32,
                                    src + offset(i, h, p));
        }
        // All host writes are above the last state plane. No partially
        // written cache line intersects state still owned by the device.
        for (int i = 0; i < Jobs; ++i) {
            int head = i / (W / Lanes), g = head / (H / G);
            float *p = src + offset(i, 0, 32);
            std::copy_n(xbc.data() + i * Lanes, Lanes, p);
            p[16] = alpha[head];
            p[17] = dt[head];
            p[18] = d[head];
            p[19] = 1.f;
            for (int j = 0; j < 8; ++j)
                std::copy_n(xbc.data() + I + (j / 4 * G + g) * K + j % 4 * 32, 32,
                            src + offset(i, (j + 1) / 8, 32 + (j + 1) % 8));
        }
        timer.at(1);
        const size_t start = first ? 0 : StateWords;
        data->sync_range_to_device_exact(start * 4, (Words - start) * 4);
        timer.at(2);
        auto h = app.create_run(*spare, *data, command);
        timer.at(3);
        h.start();
        timer.at(4);
        check(completed(h), "NPU resident scan failed");
        timer.at(5);
        std::swap(data, spare);
        data->sync_range_from_device_exact(StateWords * 4, Plane * 4);
        timer.at(6);
        Vec result(I);
        for (int i = 0; i < Jobs; ++i)
            std::copy_n(data->data() + offset(i, 0, 32), Lanes, result.data() + i * Lanes);
        finite(result);
        timer.finish();
        path.device_seconds += seconds(t);
        path.input_bytes += (Words - start) * 4;
        path.output_bytes += Plane * 4;
        ++path.calls;
        return result;
    }
};
} // namespace keep
} // namespace nano::shared
