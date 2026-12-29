// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
#pragma once
#include "variant.hpp"
#include <climits>
#include "npu_utils/flm_runtime.hpp"
#include "causal_lm.hpp"
#include <filesystem>
#include <functional>
#include <memory>
#include <string_view>

namespace nano {
struct Counters {
    uint64_t calls = 0, input_bytes = 0, output_bytes = 0;
    double device_seconds = 0;
    uint64_t head_calls = 0;
    double head_seconds = 0;
    uint64_t projection_calls = 0, weight_bytes = 0;
    double projection_seconds = 0;
    uint64_t vector_calls = 0, attention_calls = 0;
    double vector_seconds = 0;
    uint64_t mm_calls = 0, stream_calls = 0;
    double mm_seconds = 0;
};
class Nemo final : public causal_lm {
    struct Impl;
    std::unique_ptr<Impl> p;

  public:
    using Trace = std::function<void(int, std::string_view, const std::vector<float> &)>;
    explicit Nemo(uint32_t limit, const std::filesystem::path &scan = {},
                  const std::filesystem::path &head = {}, const std::filesystem::path &gemv = {},
                  bool decode_only = false, bool rounded = false, bool compensate = false,
                  const std::filesystem::path &aux = {}, flm_rt::device *borrowed = nullptr);
    ~Nemo() override;
    buffer<bf16> forward(int token) override;
    buffer<bf16> prefill(std::vector<int> &tokens, void *payload = nullptr) override;
    void set_context_length(int length) override;
    void load_weights(Q4NX &file) override;
    void enable_mm(const std::filesystem::path &asset, int threshold);
    void rank_output(bool enabled);
    void update_max_length(uint32_t capacity) override;
    void clear_context() override;
    buffer<bf16> get_k_cache(int layer, int idx) override;
    buffer<bf16> get_v_cache(int layer, int idx) override;
    int get_current_context_length() override;
    int checkpoint() override;
    int restore() override;
    void set_trace(Trace trace);
    const std::vector<float> &raw_logits() const;
    Counters counters() const;
};
} // namespace nano
