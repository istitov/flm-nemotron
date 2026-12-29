# SPDX-License-Identifier: MIT
# Copyright (c) 2026 istitov and contributors
"""Direct streams between shim DMA and XDNA 2 compute tiles."""

import sys

import numpy as np
from aie.dialects.aie import (
    AIEDevice,
    ObjectFifoPort,
    core,
    device,
    external_func,
    object_fifo,
    tile,
)
from aie.dialects.aiex import (
    dma_await_task,
    dma_start_task,
    runtime_sequence,
    shim_dma_single_bd_task,
)
from aie.extras.context import mlir_mod_ctx
from aie.helpers.dialects.ext.scf import _for as range_

cols, streams, repeats, steps = map(int, sys.argv[1:5])
assert cols in range(1, 9) and streams in (1, 2) and repeats > 0
dev = AIEDevice.npu2 if cols == 8 else getattr(AIEDevice, f"npu2_{cols}col")
if len(sys.argv) == 5:
    ni, no = 128 * 16 + steps * 288, 128 * 16 + steps * 16
elif sys.argv[5:] == ["--router"] and (cols, streams, repeats, steps) == (8, 2, 8, 1):
    # Lightning has 128 experts. Each row gets an operation and two 2688-vectors.
    ni, no = 16 + 2 * 2688, 16
else:
    raise ValueError("unexpected stream layout")


def arr(size):
    return np.ndarray[(size,), np.dtype[np.float32]]


with mlir_mod_ctx() as ctx:

    @device(dev)
    def array():
        scan = external_func("scan", inputs=[arr(ni), arr(no)])
        routes = []

        def worker(col, row, shim):
            ct = tile(col, 2 + row)
            source = object_fifo(f"in_{col}_{row}", shim, ct, 1, arr(ni))
            sink = object_fifo(f"out_{col}_{row}", ct, shim, 1, arr(no))
            routes.append((ct, source, sink))

        def compute(ct, source, sink):
            # The router keeps 128 raw and corrected scores while it selects six.
            options = {"stack_size": 12288} if sys.argv[5:] == ["--router"] else {}

            @core(ct, "scan.o", **options)
            def body():
                for _ in range_(sys.maxsize):
                    data = source.acquire(ObjectFifoPort.Consume, 1)
                    result = sink.acquire(ObjectFifoPort.Produce, 1)
                    scan(data, result)
                    source.release(ObjectFifoPort.Consume, 1)
                    sink.release(ObjectFifoPort.Produce, 1)

        for col in range(cols):
            shim = tile(col, 0)
            for row in range(streams):
                worker(col, row, shim)
        for route in routes:
            compute(*route)

        @runtime_sequence(
            arr(ni * len(routes) * repeats), arr(no * len(routes) * repeats)
        )
        def submit(src, dst):
            tasks = []
            for idx, (_, source, sink) in enumerate(routes):
                for fifo, buf, size in [(sink, dst, no), (source, src, ni)]:
                    task = shim_dma_single_bd_task(
                        fifo,
                        buf,
                        offset=idx * repeats * size,
                        sizes=[1, 1, 1, repeats * size],
                        issue_token=True,
                    )
                    tasks.append(task)
            dma_start_task(*tasks)
            dma_await_task(*tasks)

    if not ctx.module.operation.verify():
        raise ValueError("invalid MLIR")
    print(ctx.module)
