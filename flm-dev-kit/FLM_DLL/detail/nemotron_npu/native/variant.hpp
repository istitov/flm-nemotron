// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
#pragma once
namespace nano {
// The preview and reference kernels have different output types and
// instruction sets. Keep the two libraries and bundles separate.
#ifdef NANO_PREVIEW
inline constexpr bool Preview = true;
#else
inline constexpr bool Preview = false;
#endif
} // namespace nano
