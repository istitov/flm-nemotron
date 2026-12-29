// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
#pragma once
#include "weights.hpp"
#include "controls.hpp"
#include "npu_utils/npu_utils.hpp"
namespace nano::head {
#include "../head/sequence.inc"

struct Output {
    static constexpr int Pad = 3328;
    static constexpr size_t Size = size_t(V) * Pad * 17 / 16;
    static_assert(Size == 463470592);
    flm_rt::device device;
    npu_xclbin_manager manager;
    npu_app_manager *owner;
    npu_app app;
    buffer<u8> weights;
    using Score = std::conditional_t<Preview, float, bf16>;
    buffer<Score> y;
    buffer<bf16> x;
    FixedRun fixed;
    uint64_t calls = 0;
    double elapsed = 0;
    Output(const fs::path &path, buffer<u8> &packed, const Vec &rms, flm_rt::device *host = nullptr)
        : device(host ? *host : flm_rt::device(0)), manager(npu_device::device_npu2, &device, false),
          owner(manager.register_xclbin(fs::canonical(path).string())), app(owner->create_app()),
          weights(app.create_bo_buffer<u8>(Size)), y(app.create_bo_buffer<Score>(V)),
          x(app.create_bo_buffer<bf16>(2 * Pad)) {
        check(packed.size() == Size && rms.size() == D, "bad output head");
        reorder_cpy_q80(weights.data(), packed, Pad, 4);
// Nano's Q8 file uses two 16-row panels. FLM 1.0.17 Qwen expects 32
// contiguous values per column. Scales already use [8,32] order.
#pragma omp parallel for schedule(static)
        for (size_t block = 0; block < Size / 8704; ++block) {
            uint8_t *codes = weights.data() + block * 8704 + 512;
            alignas(64) uint8_t panels[8192];
            std::memcpy(panels, codes, sizeof(panels));
            for (int col = 0; col < 256; ++col) {
                std::memcpy(codes + col * 32, panels + col * 16, 16);
                std::memcpy(codes + col * 32 + 16, panels + 4096 + col * 16, 16);
            }
        }
        weights.sync_to_device();
        x.memset(0);
        for (int i = 0; i < D; ++i)
            x[Pad + i] = bf16(rms[i]);
        generate_seq(app.seq(), V, Pad);
        bind_control(app);
        // FLM_DLL materializes the control sequence in create_run().
    }
    Vec execute(const Vec &hidden) {
        check(hidden.size() == D, "hidden dimension");
        auto start = Clock::now();
        timing::Span timer(start, "head", V, D);
        for (int i = 0; i < D; ++i)
            x[i] = bf16(hidden[i]);
        timer.at(1);
        x.sync_to_device();
        timer.at(2);
        auto &&run = fixed.bind(app, y, weights, x);
        timer.at(3);
        run.start();
        timer.at(4);
        check(completed(run), "NPU head failed");
        timer.at(5);
        y.sync_from_device();
        timer.at(6);
        Vec result(V);
        for (int i = 0; i < V; ++i)
            result[i] = float(y[i]);
        finite(result);
        ++calls;
        timer.finish();
        elapsed += seconds(start);
        return result;
    }
};
} // namespace nano::head
