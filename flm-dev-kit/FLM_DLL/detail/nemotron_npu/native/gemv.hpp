// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
#pragma once
#include "weights.hpp"
#include "controls.hpp"
#ifdef NANO_ONE_LAYOUT
#include "prefill.hpp"
#endif
#include "npu_utils/npu_utils.hpp"
#include <map>
#include <memory>

namespace nano::gemv {
#include "../gemv/sequence.inc"
constexpr int Max = 12544, Packet = 13376;
struct Plan {
    int m, k;
    npu_app app;
    buffer<bf16> x;
    buffer<float> y;
    Plan(npu_app_manager *owner, int rows, int cols)
        : m(rows), k(cols), app(owner->create_app()), x(app.create_bo_buffer<bf16>(Packet)),
          y(app.create_bo_buffer<float>(rows)) {
        check(k > 0 && k <= Max && k % 256 == 0 && m > 0 && m % 1024 == 0 && m <= 18432,
              "bad projection geometry");
        generate_q41(app.seq(), m, k);
        bind_control(app);
    }
    void pack(const float *data, int n, timing::Span &timer) {
        check(n <= k && n > k - 256 && n % 32 == 0, "bad activation length");
        x.memset(0);
        for (int i = 0; i < n; ++i)
            x[i] = bf16(data[i]);
        const uint16_t meta[2] = {uint16_t(k / 256), uint16_t(m / 1024)};
        std::memcpy(static_cast<void *>(x.data() + 13328), meta, sizeof(meta));
        timer.at(1);
        x.sync_to_device();
    }
};
struct Device {
    flm_rt::device device;
    npu_xclbin_manager manager;
    npu_app_manager *owner;
    std::map<std::pair<int, int>, std::unique_ptr<Plan>> shapes;
    uint64_t calls = 0, input_bytes = 0, output_bytes = 0, weight_bytes = 0;
    double elapsed = 0;
    bool compensate = false;
    explicit Device(const fs::path &path, flm_rt::device *host = nullptr)
        : device(host ? *host : flm_rt::device(0)), manager(npu_device::device_npu2, &device, false),
          owner(manager.register_xclbin(fs::canonical(path).string())) {}
    Plan &get(int rows, int cols) {
        auto &p = shapes[{rows, cols}];
        if (!p)
            p = std::make_unique<Plan>(owner, rows, cols);
        return *p;
    }
};
struct Projection {
    Device &dev;
    int rows, cols;
    Plan &plan;
    buffer<u8> w;
    FixedRun fixed;
    static constexpr int storage_cols(int padded) {
#ifdef NANO_ONE_LAYOUT
        return mm::padded(padded);
#else
        return padded;
#endif
    }
    Projection(Device &device, buffer<u8> &packed, int m, int k)
        : dev(device), rows(m), cols(k),
          plan(device.get((m + 1023) / 1024 * 1024, (k + 255) / 256 * 256)),
          w(plan.app.create_bo_buffer<u8>(size_t(plan.m) * storage_cols(plan.k) * 5 / 8)) {
        check(rows % 32 == 0 && packed.size() == size_t(rows) * plan.k * 5 / 8,
              "wrong Q4_1 matrix size");
        w.memset(0);
#ifdef NANO_ONE_LAYOUT
        mm::pack(w.data(), packed.data(), m, k);
#else
        reorder_q41(w.data(), packed, plan.k, 4);
#endif
        w.sync_to_device();
    }
    void once(const float *in, float *out) {
        auto t = Clock::now();
        timing::Span timer(t, "projection", rows, cols);
        plan.pack(in, cols, timer);
        timer.at(2);
        auto &&h = fixed.bind(plan.app, plan.y, w, plan.x);
        timer.at(3);
        h.start();
        timer.at(4);
        check(completed(h), "NPU Q4_1 projection failed");
        timer.at(5);
        plan.y.sync_from_device();
        timer.at(6);
        std::copy_n(plan.y.data(), rows, out);
        ++dev.calls;
        dev.input_bytes += Packet * sizeof(bf16);
        dev.output_bytes += plan.m * sizeof(float);
        dev.weight_bytes += size_t(plan.m) * plan.k * 5 / 8;
        timer.finish();
        dev.elapsed += seconds(t);
    }
    void run(const float *in, float *out) {
        once(in, out);
        if (!dev.compensate)
            return;
        Vec low(cols), extra(rows);
        for (int i = 0; i < cols; ++i)
            low[i] = in[i] - float(plan.x[i]);
        once(low.data(), extra.data());
        for (int i = 0; i < rows; ++i)
            out[i] += extra[i];
    }
};
} // namespace nano::gemv
