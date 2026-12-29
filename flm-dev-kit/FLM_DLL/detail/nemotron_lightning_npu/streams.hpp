// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
#pragma once
#include "npu_utils/npu_utils.hpp"

namespace flm::nemotron::lt {
// One returned packet stream and one input stream per compute tile, both
// with completion tokens. Match the fixed task order in NemotronLightning/gen.py.
inline void lightning_stream(npu_sequence *seq, bool router) {
    constexpr npu_tiles tiles[] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    const uint32_t rx = router ? 8 * 16 : 16 * (2048 + 16 * 8);
    const uint32_t tx = router ? 8 * (16 + 2 * 2688) : 16 * (2048 + 288 * 8);
    seq->clear_cmds();
    for (uint32_t i = 0; i < 16; ++i) {
        const auto channel = i % 2 ? it_channel_1 : it_channel_0;
        seq->npu_dma_memcpy_nd(4, 1, S2MM, tiles[i / 2], i % 2 ? bd_2 : bd_0, channel,
                               {0, 0, 0, i * rx}, {1, 1, 1, rx}, {0, 0, 0, 1}, -1, 0, true);
        seq->npu_dma_memcpy_nd(4, 0, MM2S, tiles[i / 2], i % 2 ? bd_3 : bd_1, channel,
                               {0, 0, 0, i * tx}, {1, 1, 1, tx}, {0, 0, 0, 1}, -1, 0, true);
    }
    for (auto tile : tiles) {
        for (auto channel : {it_channel_0, it_channel_1}) {
            seq->npu_dma_wait(tile, S2MM, channel);
            seq->npu_dma_wait(tile, MM2S, channel);
        }
    }
    seq->cmds2seq();
}
} // namespace flm::nemotron::lt
