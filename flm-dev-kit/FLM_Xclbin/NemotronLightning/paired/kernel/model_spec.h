// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
#pragma once
#define Q4NX_ROW_BLOCK_SIZE 32
#define Q4NX_COL_BLOCK_SIZE 256
#define Q4NX_GROUP_SIZE 32
#define PARALLEL_ROWS 16
#define ROW_PASSES 2
#define __Q4_0__ 0
#define __Q4_1__ 1
#define __Q4_K__ 2
#define QUANT_TYPE __Q4_1__
#define QUANT_HAS_MIN 1
#define QUANT_BLOCK q41_block_t
#define QMM_LIMB_PRECISION 1
struct q41_block_t {
    bf16 scales[256];
    bf16 mins[256];
    uint4 qs[4096];
};
static_assert(sizeof(q41_block_t)==5120);
