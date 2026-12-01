// Copyright (c) 2026, FlexBal contributors
#pragma once
#include "mega_moe_balance_layout.hpp"
#if defined(__NPU_DEVICE__)
#include "kernel_operator.h"
#include "timer/ascend_timer_device.hpp"

namespace MegaMoeBalance {
using namespace AscendC;

// Each AIV owns disjoint DMA chunks and one monotonic cache line per
// (projection, replica). A Cube can use a completed stripe immediately.
struct MxReplica {
    __gm__ int64_t* desc = nullptr;
    MegaMoeTrainTimerDevice* timer = nullptr;

    __aicore__ inline void Bind(GM_ADDR descriptor) { desc = reinterpret_cast<__gm__ int64_t*>(descriptor); }
    __aicore__ inline __gm__ int32_t* Line(uint32_t matrix, uint32_t slot, uint32_t worker) const
    {
        return reinterpret_cast<__gm__ int32_t*>(desc[kReady]) +
               ((matrix * desc[kPhysicalExperts] + slot) * desc[kAicWorkers] + worker) * kReadyLineInts;
    }
    __aicore__ inline void Wait(uint32_t matrix, uint32_t slot, uint32_t stripes) const
    {
        if (!desc || slot < desc[kHomeExperts]) return;
        for (uint32_t w = 0; w < desc[kAicWorkers]; ++w)
            while (ReadGmByPassDCache(Line(matrix, slot, w)) < int32_t(stripes)) {}
        DataSyncBarrier<MemDsbT::ALL>();
    }
    __aicore__ inline void Move(GM_ADDR dst, GM_ADDR src, uint32_t bytes, uint32_t ub,
                                uint32_t worker, uint32_t workers) const
    {
        constexpr uint32_t chunk = 1024;
        LocalTensor<uint8_t> tmp(TPosition::VECCALC, ub, chunk);
        GlobalTensor<uint8_t> input, output;
        input.SetGlobalBuffer(src);
        output.SetGlobalBuffer(dst);
        input.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        output.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        for (uint32_t i = worker * chunk; i < bytes; i += workers * chunk) {
            const uint32_t count = bytes - i < chunk ? bytes - i : chunk;
            DataCopyExtParams cp{1, count, 0, 0, 0};
            DataCopyPad(tmp, input[i], cp, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            DataCopyPad(output[i], tmp, cp);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }

    __aicore__ inline void Pull(GM_ADDR const* windows, uint64_t base, uint32_t rank, uint32_t h, uint32_t f,
                                GM_ADDR w1, GM_ADDR s1, GM_ADDR w2, GM_ADDR s2, uint32_t ub, bool backward, uint32_t projection = 2) const
    {
        if (!desc) return;
        PipeBarrier<PIPE_ALL>();
        const uint32_t home = desc[kHomeExperts], slots = desc[kPhysicalExperts];
        const uint32_t worker = GetBlockIdx() / 2, workers = GetBlockNum();
        auto* map = reinterpret_cast<__gm__ int32_t*>(desc[kPhysicalMap]);
        for (uint32_t slot = home; slot < slots; ++slot) {
            const int expert = ReadGmByPassDCache(map + rank * slots + slot);
            if (expert < 0) continue;
            for (uint32_t pass = 0; pass < 2; ++pass) {
                const uint32_t m = backward ? 1 - pass : pass;
                if (projection < 2 && projection != m) continue;
                const uint32_t depth = backward ? (m ? h : 2 * f) : (m ? f : h);
                const uint32_t rows = backward ? (m ? f : h) : (m ? h : f);
                const uint32_t halves = !m && !backward ? 2 : 1;
                const uint64_t plane = uint64_t(halves) * rows * depth;
                const auto src = windows[expert / home] + base + desc[m ? kWeight2Offset : kWeight1Offset]
                                 + uint64_t(expert % home) * plane * 2;
                const auto data = (m ? w2 : w1) + slot * plane;
                const auto scale = (m ? s2 : s1) + slot * plane / 32;
                for (uint32_t row = 0; row < rows; row += 256) {
                    MegaMoeTrainTimerPassiveScope transfer(timer, m ? MegaMoeTrainTimer::AIV_REPLICA_W2
                                                                    : MegaMoeTrainTimer::AIV_REPLICA_W1,
                                                            slot, row, 256, 0, 256, 256, depth, depth);
                    for (uint32_t half = 0; half < halves; ++half) {
                        const uint64_t offset = uint64_t(half * rows + row) * depth;
                        Move(data + offset, src + offset, 256 * depth, ub, worker, workers);
                        Move(scale + offset / 32, src + plane + offset / 32, 8 * depth, ub, worker, workers);
                    }
                    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
                    DataSyncBarrier<MemDsbT::ALL>();
                    WriteGmByPassDCache(Line(m, slot, worker), int32_t(row / 256 + 1));
                }
            }
        }
    }
};
}
#endif
