// SPDX-License-Identifier: BSD-3-Clause
// FP32 exponential using the NumPy 2.5.5 range reduction, coefficients and
// evaluation order from loops_exponent_log.dispatch.c.src and npy_simd_data.h.
// Copyright (c) 2005-2025, NumPy Developers. See LICENSE-NUMPY.
#pragma once
#include <cmath>
#include <limits>

namespace flm::nemotron::lt {
// The worker used the vector exponential for SiLU, state decay and attention.
// A one-bit change can flip rounding to BF16 at the next projection boundary.
inline float vector_exp(float x) {
    if (std::isnan(x))
        return x;
    if (x >= 88.72283935546875f)
        return std::numeric_limits<float>::infinity();
    if (x <= -103.97208404541015625f)
        return 0;
    const float k = std::nearbyint(x * 1.44269504088896340736f);
    x = std::fma(k, -6.93145752e-1f, x);
    x = std::fma(k, -1.42860677e-6f, x);
    float p = std::fma(5.082762527590693718096e-04f, x, 6.757896990527504603057e-03f);
    p = std::fma(p, x, 5.114512081637298353406e-02f);
    p = std::fma(p, x, 2.473615434895520810817e-01f);
    p = std::fma(p, x, 7.257664613233124478488e-01f);
    p = std::fma(p, x, 1.0f);
    const float q = std::fma(std::fma(2.159509375685829852307e-02f, x,
                                     -2.742335390411667452936e-01f), x, 1.0f);
    return std::ldexp(p / q, int(k));
}
} // namespace flm::nemotron::lt
