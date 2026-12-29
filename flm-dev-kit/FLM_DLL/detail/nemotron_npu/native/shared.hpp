// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
// An alternate controller for one XRT hardware context. The same 32 tiles
// take either a projection or a stream of vector or scan packets. The
// transfer lengths are fixed by the command, never by model data.
#pragma once
#include "gemv.hpp"
#include "resident.hpp"
#include <tuple>

namespace nano::shared {
constexpr int Tiles = 32, Input = 1280, Output = 32;

struct Shape {
    int parts, rounds, jobs, steps;
    auto operator<=>(const Shape &) const = default;
    int inputs() const { return Tiles * jobs * parts * Input; }
    int outputs() const { return Tiles * jobs * rounds * Output; }

    // One shim stream supplies a pair of rows of compute tiles. It
    // alternates 5120-byte chunks for its two recipients. The output
    // stream of a column collects 32 floats from each of four tiles.
    int src(int i, int piece) const {
        int tile = i % Tiles, job = i / Tiles;
        return (((tile / 2 * jobs + job) * parts + piece) * 2 + tile % 2) * Input;
    }
    int dst(int i, int piece) const {
        int tile = i % Tiles, job = i / Tiles;
        return (((tile / 4 * jobs + job) * rounds + piece) * 4 + tile % 4) * Output;
    }
};
struct Op {
    int in, out;
};
constexpr Op ops[] = {{0, 0},     {6288, 3136}, {6288, 3136}, {3152, 3136}, {5488, 608},
                      {304, 192}, {2896, 960},  {0, 0},       {5392, 1360}, {6288, 3136}};
inline Shape shape(int op, int slots, int steps) {
    if (op == 0) {
        check(slots == Jobs && (steps == 1 || steps == 8), "bad scan shape");
        return {steps == 1 ? 2 : 4, steps == 1 ? 65 : 68, Jobs / Tiles, steps};
    }
    if (op == 9) {
        check(slots == 64 && !steps, "bad residual and normalization shape");
        return {5, 98, 2, 0};
    }
    check(op >= 1 && op <= 8 && ops[op].in && (slots == 32 || slots == 128) && !steps,
          "bad vector shape");
    return {(ops[op].in + Input - 1) / Input, (ops[op].out + Output - 1) / Output, slots / Tiles,
            0};
}
inline void program(npu_sequence *seq, Shape q) {
    const npu_tiles tiles[] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    seq->clear_cmds();
    // Exactly the same multicast, port and packet IDs as generate_q41().
    seq->npu_dma_memcpy_nd(2, 2, MM2S, IT0, bd_0, it_channel_0, {0, 0, 0, 0},
                           {1, 1, 1, gemv::Packet}, {0, 0, 0, 1}, 0, 0, false, aggressive_cache);
    uint32_t rx = q.outputs() / 8, tx = q.inputs() / 16;
    for (uint32_t i = 0; i < 8; ++i) {
        seq->npu_dma_memcpy_nd(4, 0, S2MM, tiles[i], bd_1, it_channel_0, {0, 0, 0, i * rx},
                               {1, 1, 1, rx}, {0, 0, 0, 1}, -1, 0, true, aggressive_cache);
        seq->npu_dma_memcpy_nd(4, 1, MM2S, tiles[i], bd_2, it_channel_1, {0, 0, 0, 2 * i * tx},
                               {1, 1, 1, tx}, {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
        seq->npu_dma_memcpy_nd(4, 1, MM2S, tiles[i], bd_3, it_channel_0,
                               {0, 0, 0, (2 * i + 1) * tx}, {1, 1, 1, tx}, {0, 0, 0, 1}, i ? -1 : 1,
                               0, false, aggressive_cache);
    }
    for (auto tile : tiles)
        seq->npu_dma_wait(tile, S2MM, it_channel_0);
    seq->cmds2seq();
}

struct Plan {
    Shape q;
    npu_app app;
    buffer<float> src, dst;
    buffer<bf16> command;
    FixedRun fixed;
    Plan(gemv::Device &array, Shape spec)
        : q(spec), app(array.owner->create_app()), src(app.create_bo_buffer<float>(q.inputs())),
          dst(app.create_bo_buffer<float>(q.outputs())),
          command(app.create_bo_buffer<bf16>(gemv::Packet)) {
        program(app.seq(), q);
        bind_control(app);
        src.memset(0);
        src.sync_to_device(); // Idle tiles always receive an opcode of zero.
        command.memset(0);
        const uint16_t meta[] = {0, uint16_t(q.parts), uint16_t(q.rounds), uint16_t(q.jobs),
                                 uint16_t(q.steps)};
        std::memcpy(static_cast<void *>(command.data() + 13328), meta, sizeof(meta));
        command.sync_to_device();
    }

    void execute(Xdna &path, int op, int slots, int lanes) {
        auto t = Clock::now();
        timing::Span timer(t, op ? "vector" : "scan", op, q.steps);
        const int ni = op ? ops[op].in : path.ni, no = op ? ops[op].out : path.no;
        check(ni <= path.ni && no <= path.no && ni <= q.parts * Input && no <= q.rounds * Output &&
                  slots == q.jobs * Tiles,
              "packet overflow");
        int up = lanes ? q.inputs() / Tiles * ((lanes + 1) / 2 * 2) : q.inputs();
        int down = lanes ? q.outputs() / Tiles * ((lanes + 3) / 4 * 4) : q.outputs();
        for (int i = 0; i < slots; ++i) {
            if (lanes && i % Tiles >= lanes)
                continue;
            const float *p = path.src + i * path.ni;
            for (int j = 0; j < q.parts; ++j)
                std::copy_n(p + j * Input, std::min(Input, ni - j * Input),
                            src.data() + q.src(i, j));
        }
        timer.at(1);
        src.sync_to_device(up);
        timer.at(2);
        auto &h = fixed.bind(app, dst, src, command);
        timer.at(3);
        h.start();
        timer.at(4);
        check(completed(h), "NPU combined kernel failed");
        timer.at(5);
        dst.sync_from_device(down);
        timer.at(6);
        for (int i = 0; i < slots; ++i) {
            if (lanes && i % Tiles >= lanes)
                continue;
            for (int j = 0; j < q.rounds; ++j)
                std::copy_n(dst.data() + q.dst(i, j), std::min(Output, no - j * Output),
                            path.dst + i * path.no + j * Output);
        }
        timer.finish();
        path.device_seconds += seconds(t);
        path.input_bytes += up * sizeof(float);
        path.output_bytes += down * sizeof(float);
        ++path.calls;
    }
};

struct Array : PacketEngine {
    gemv::Device &dev;
    std::map<std::pair<Shape, int>, std::unique_ptr<Plan>> plans;
    std::unique_ptr<keep::Scan> resident;
    explicit Array(gemv::Device &d) : dev(d) {}
    Vec step(Xdna &path, const Vec &xbc, const Vec &alpha, const Vec &dt, const Vec &d,
             const Vec &state, std::shared_ptr<Retained> &owner) override {
        if (!resident)
            resident = std::make_unique<keep::Scan>(dev);
        return resident->step(path, xbc, alpha, dt, d, state, owner);
    }
    void run(Xdna &path, int op, int slots) override {
        auto q = shape(op, slots, op ? 0 : path.steps);
        // A lane mask belongs only to the next dispatch.
        int lanes = path.active_lanes;
        path.active_lanes = 0;
        check(lanes >= 0 && lanes <= Tiles, "invalid lane count");
        auto &plan = plans[{q, lanes}];
        if (!plan)
            plan = std::make_unique<Plan>(dev, q);
        plan->execute(path, op, slots, lanes);
    }
};
} // namespace nano::shared
