// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
#pragma once
#include "npu_utils/npu_utils.hpp"
#include <cstring>
#include <optional>
#include <stdexcept>
#include <vector>

namespace nano {
inline bool completed(flm_rt::run &op) {
#ifdef FLM_USE_HRX
    return op.wait() == ERT_CMD_STATE_COMPLETED;
#else
    return op.wait(5000) == ERT_CMD_STATE_COMPLETED;
#endif
}

// Only for immutable BO bindings. Each projection owns its own handle even
// when several matrices share a Plan. The resident scan rotates its state
// buffers and must bind a fresh command on every call.
struct FixedRun {
#ifdef NANO_SHARED
    std::optional<flm_rt::run> handle;
    template <class... Args> flm_rt::run &bind(npu_app &app, Args &...args) {
        if (!handle)
            handle.emplace(app.create_run(args...));
        return *handle;
    }
#else
    template <class... Args> flm_rt::run bind(npu_app &app, Args &...args) {
        return app.create_run(args...);
    }
#endif
};
#if defined(NANO_CONTROLS) && !defined(FLM_USE_HRX)
// Select by the whole transaction, including offsets and argument order.
// An unknown program is a build error. Never assemble during generation.
inline std::vector<char> control_image(const uint32_t *data, size_t words) {
    if (!data || !words)
        throw std::runtime_error("empty XRT control sequence");
#include "controls.inc"
    throw std::runtime_error("unrecognized XRT control sequence");
}
inline void bind_control(npu_app &app) { app.set_elf_writer(control_image); }
#else
// HRX consumes the transaction directly, without an XRT ELF.
inline void bind_control(npu_app &) {}
#endif
} // namespace nano
