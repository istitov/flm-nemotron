// SPDX-License-Identifier: MIT
#include "engines.hpp"
#include "nemotron.hpp"
#include <cstdio>

namespace flm::nemotron {
std::unique_ptr<causal_lm> open_nano(const Options &o) {
    if (!o.context || o.context > nano_limit)
        throw std::invalid_argument("Nano 4B requires 1..8192 context tokens");
    auto model = std::make_unique<nano::Nemo>(
        o.context, std::filesystem::path{}, o.assets / "q8.xclbin", o.assets / "shared.xclbin",
        false, false, false, std::filesystem::path{}, &o.device);
    model->rank_output(true);
    model->enable_mm(o.assets / "mm.xclbin", 64);
    Q4NX file(o.model.string());
    model->load_weights(file);
    return model;
}

void report_nano(const causal_lm &model) noexcept {
    const auto c = static_cast<const nano::Nemo &>(model).counters();
    std::fprintf(stderr, "Nano projections=%llu batched=%llu heads=%llu\n",
                 (unsigned long long)c.projection_calls, (unsigned long long)c.mm_calls,
                 (unsigned long long)c.head_calls);
}
} // namespace flm::nemotron
