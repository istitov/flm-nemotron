# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# SPDX-License-Identifier: MIT
# XDNA 2 Lightning projection layout, adapted from the FLM LM head.
import sys

import numpy as np
from ml_dtypes import bfloat16
import aie.dialects.aie as aie
from aie.extras.context import mlir_mod_ctx
from utils import generate_tile_map, mlir_context
from q4k_mm import lm_head_column, W_PKT_ID


def lm_head_top():
    rows, cols = 4, 8
    block_rows = 32
    # A Q4_1 block has 32 x 256 weights at five bits per weight including
    # scales and minima. The activation packet always holds 13,376 BF16s.
    weight_words = block_rows * 256 * 5 // 16
    packet_words = 13376
    bf = np.dtype[bfloat16]
    fp = np.dtype[np.float32]
    with mlir_mod_ctx() as ctx:
        @aie.device(aie.AIEDevice.npu2)
        def device_body():
            it, mt, ct = generate_tile_map(rows + 2, cols)
            mctx = mlir_context()
            mctx.data_ty("x_ty", (packet_words // 2, 2), bf)
            mctx.data_ty("w_ty", (weight_words, 1), bf)
            mctx.data_ty("y_ty", (block_rows, 1), fp)
            # Each weight stream serves two cores. Each output stream
            # carries a 128-float stripe for every row of the request.
            mctx.data_ty("w_mem_ty", (weight_words * 2, 1), bf)
            mctx.data_ty("y_mem_ty", (block_rows * rows, 1), fp)
            mctx.parameter("W_BLOCK_SIZE", weight_words)
            mctx.parameter("Q4NX_ROW_BLOCK_SIZE", block_rows)
            mctx.func("qmm", [mctx.y_ty, mctx.y_ty, mctx.w_ty, mctx.w_ty, mctx.x_ty])
            for col in range(cols):
                cores = [ct[i][col] for i in range(rows)]
                # The first column shares one channel with X.
                opts = {"w_pkt_id": W_PKT_ID} if col == 0 else {}
                lm_head_column(cores, mt[col], it[col], it[0], mctx, **opts)

        print(ctx.module)


if __name__ == "__main__":
    if sys.argv[1:] != ["LIGHTNING_30B"]:
        raise SystemExit("Usage: lm_head_aie.py LIGHTNING_30B")
    lm_head_top()
