// SPDX-License-Identifier: MIT
#pragma once
#include "causal_lm.hpp"
#include <filesystem>
#include <memory>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include "npu_utils/flm_runtime.hpp"

#if defined(_WIN32)
#  if defined(NEMOTRON_EXPORTS)
#    define FLM_NEMOTRON_API __declspec(dllexport)
#  else
#    define FLM_NEMOTRON_API __declspec(dllimport)
#  endif
#else
#  define FLM_NEMOTRON_API __attribute__((visibility("default")))
#endif

namespace flm::nemotron {
// Link the engines as FLM libraries. No code, AIE images or commands are
// imported from a model folder. FLM owns the NPU device and the tokenizer.
struct Options {
    flm_rt::device &device;
    std::filesystem::path model;
    std::filesystem::path assets;
    uint32_t context;
};
constexpr uint32_t nano_limit = 8192;

// Only the Q4_1 decode projections change. Both profiles run the
// recurrent update on the host. Read once during model loading.
inline bool split_projections() {
    const char *env = std::getenv("FLM_NANO_PLACEMENT");
    const std::string_view mode = env ? env : "";
    if (mode.empty() || mode == "aligned")
        return true;
    if (mode == "unsplit")
        return false;
    throw std::invalid_argument("FLM_NANO_PLACEMENT must be aligned or unsplit");
}

FLM_NEMOTRON_API std::unique_ptr<causal_lm> open_nano(const Options &options);
FLM_NEMOTRON_API void report_nano(const causal_lm &model) noexcept;
} // namespace flm::nemotron
#undef FLM_NEMOTRON_API
