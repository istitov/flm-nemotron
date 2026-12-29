// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
#include "transfer.hpp"
// The prefill kernel applies a group of 256 tokens to
// each projection. A one-layout build can borrow the decode weight BO.
#pragma once
#include "weights.hpp"
#include "controls.hpp"
#include "npu_utils/npu_utils.hpp"
#include "seq_gen.hpp"
#include <map>
#include <memory>

namespace nano::mm {
constexpr int Batch = 256, BlockBytes = 5120;
constexpr int padded(int n) { return ((n + 511) / 512) * 512; }

// Convert the existing packed rows into two 512-byte-interleaved pairs in each
// group of four 32-row blocks. The K and M tails are all-zero Q4_1 blocks.
inline void pack(u8 *dst, const u8 *source, int m, int k) {
    check(m > 0 && m % 32 == 0 && k > 0 && k % 32 == 0, "matrix layout");
    const int cols = (k + 255) / 256;
    size_t pos = 0;
    for (int row = 0; row < padded(m) / 32; row += 4) {
        for (int col = 0; col < padded(k) / 256; col++) {
            for (int pair = 0; pair < 4; pair += 2)
                for (int piece = 0; piece < 10; piece++)
                    for (int t = 0; t < 2; t++) {
                        int r = row + pair + t;
                        auto offset = (size_t(r) * cols + col) * BlockBytes + piece * 512;
                        if (r < m / 32 && col < cols)
                            std::memcpy(dst + pos, source + offset, 512);
                        else
                            std::memset(dst + pos, 0, 512);
                        pos += 512;
                    }
        }
    }
    check(pos == size_t(padded(m)) * padded(k) * 5 / 8, "MM packing length");
}
struct Plan {
    int m, k;
    npu_app app;
    buffer<bf16> x, y;
    Plan(npu_app_manager *manager, int rows, int cols)
        : m(rows), k(cols), app(manager->create_app()),
          x(app.create_bo_buffer<bf16>(size_t(Batch) * k)),
          y(app.create_bo_buffer<bf16>(size_t(Batch) * m)) {
        check(k > 0 && k <= 12800 && k % 512 == 0 && m > 0 && m % 512 == 0 && m <= 17920,
              "unsupported prefill shape");
        gen_dequant_mm(app.seq(), Batch, m, k, 0, 0, flm_q41);
        bind_control(app);
    }
};
struct Device {
    flm_rt::device device;
    npu_xclbin_manager manager;
    npu_app_manager *owner;
    std::map<std::pair<int, int>, std::unique_ptr<Plan>> shapes;
    uint64_t calls = 0, input_bytes = 0, output_bytes = 0, weight_bytes = 0;
    double elapsed = 0;
    explicit Device(const fs::path &path, flm_rt::device *host = nullptr)
        : device(host ? *host : flm_rt::device(0)), manager(npu_device::device_npu2, &device, false),
          owner(manager.register_xclbin(fs::canonical(path).string())) {}
    Plan &get(int m, int k) {
        auto &p = shapes[{m, k}];
        if (!p)
            p = std::make_unique<Plan>(owner, m, k);
        return *p;
    }
};
struct Projection {
    Device &dev;
    int rows, cols;
    Plan &plan;
    buffer<u8> w;
    FixedRun fixed;
    Projection(Device &device, buffer<u8> &packed, int m, int k, buffer<u8> *shared = nullptr)
        : dev(device), rows(m), cols(k), plan(device.get(padded(m), padded(k))),
          w(shared ? buffer<u8>(*shared)
                   : plan.app.create_bo_buffer<u8>(size_t(plan.m) * plan.k * 5 / 8)) {
        check(packed.size() == size_t(m / 32) * ((k + 255) / 256) * BlockBytes,
              "wrong packed MM input size");
        if (shared) {
            check(w.has_bo() && w.size() >= size_t(plan.m) * plan.k * 5 / 8,
                  "short shared weight allocation");
        } else {
            pack(w.data(), packed.data(), m, k);
            w.sync_to_device();
        }
    }
    void run(int n, const float *input, float *output) {
        check(n > 0 && n <= Batch, "wrong MM token count");
        auto t = Clock::now();
        timing::Span timer(t, "mm", rows, cols);
        prefill::pack(plan.x.data(), input, n, cols, plan.k, Batch);
        timer.at(1);
        plan.x.sync_to_device();
        timer.at(2);
        auto &&h = fixed.bind(plan.app, plan.y, plan.x, w);
        timer.at(3);
        h.start();
        timer.at(4);
        check(completed(h), "NPU MM failed");
        timer.at(5);
        plan.y.sync_from_device();
        timer.at(6);
        prefill::unpack(output, plan.y.data(), n, rows, plan.m);
        ++dev.calls;
        dev.input_bytes += plan.x.size() * sizeof(bf16);
        dev.output_bytes += plan.y.size() * sizeof(bf16);
        dev.weight_bytes += size_t(plan.m) * plan.k * 5 / 8;
        timer.finish();
        dev.elapsed += seconds(t);
    }
};
} // namespace nano::mm
