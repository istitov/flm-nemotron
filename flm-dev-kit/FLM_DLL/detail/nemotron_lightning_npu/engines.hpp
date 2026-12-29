// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
#pragma once
#include "../nemotron_npu/engines.hpp"

namespace flm::nemotron {
constexpr uint32_t lightning_limit = 8192;
__attribute__((visibility("default"))) std::unique_ptr<causal_lm> open_lightning(const Options &options);
} // namespace flm::nemotron
