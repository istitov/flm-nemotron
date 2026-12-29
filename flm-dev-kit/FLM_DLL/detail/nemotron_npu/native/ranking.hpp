// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
// Alternative BF16 interface for the FP32 head. Keep exact ties and change
// only a narrowed tie at the maximum. All sampling decisions remain in FLM.
#pragma once
#include "weights.hpp"
namespace nano {
// The FLM host type flushes subnormals on conversion from float.
inline float adjacent_score(float rounded, bool up) {
    constexpr float least = std::numeric_limits<float>::min();
    if (rounded == 0)
        return up ? least : -least;
    auto bits = std::bit_cast<uint32_t>(rounded);
    if ((rounded > 0) == up)
        bits += 0x10000u;
    else
        bits -= 0x10000u;
    float value = std::bit_cast<float>(bits);
    return std::abs(value) < least ? std::copysign(0.f, value) : value;
}
inline void preserve_max(const Vec &raw, buffer<bf16> &result) {
    check(!raw.empty() && raw.size() == result.size(), "invalid score shape");
    float peak = *std::max_element(raw.begin(), raw.end());
    float rounded = float(bf16(peak));
    const auto higher = adjacent_score(rounded, true);
    const auto lower = adjacent_score(rounded, false);
    // Compare the increase in squared error of the two monotone encodings.
    // Avoid bias toward any token index or sign. Both sets may contain ties.
    double cost_up = 0, cost_down = 0;
    bool mixed = false;
    for (size_t j = 0; j < raw.size(); j++) {
        float x = raw[j], y = float(result[j]);
        if (!std::isfinite(x) || !std::isfinite(y))
            throw std::runtime_error("nonfinite head output");
        if (y != rounded)
            continue;
        auto penalty = [&](double value) { return (value - y) * ((value - x) + (double(y) - x)); };
        if (x == peak)
            cost_up += penalty(higher);
        else {
            mixed = true;
            cost_down += penalty(lower);
        }
    }
    if (!mixed)
        return;
    const bool promote = cost_up < cost_down;
    const float value = promote ? higher : lower;
    check(std::isfinite(value), "score range");
    for (size_t j = 0; j < raw.size(); j++)
        if (float(result[j]) == rounded && ((raw[j] == peak) == promote))
            result[j] = bf16(value);
}
} // namespace nano
