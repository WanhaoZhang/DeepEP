// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// W8A8 training-only ping-pong DMA; preserve the existing FP32 route order
// and the separate routed/shared BF16 rounding boundaries.
#pragma once

namespace MegaMoeImpl {
// BF16 -> FP32 conversion is exact. Keep one FP32 add per route in its
// original position while avoiding the temporary FP32 UB round trip.
__simd_vf__ inline void AccumulateW8A8RouteVF(__ubuf__ float* sum, __ubuf__ bfloat16_t* input,
                                             uint32_t length, bool first)
{
    static constexpr Reg::CastTrait cast = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                     Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    uint32_t remaining = length;
    for (uint16_t i = 0; i < (length + 63U) / 64U; ++i) {
        auto mask = Reg::UpdateMask<float>(remaining);
        Reg::RegTensor<bfloat16_t> raw;
        Reg::RegTensor<float> value, prior, result;
        Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw, input + i * 64U);
        Reg::Cast<float, bfloat16_t, cast>(value, raw, mask);
        if (first) {
            Reg::DataCopy(sum + i * 64U, value, mask);
        } else {
            Reg::DataCopy(prior, sum + i * 64U);
            Reg::Add(result, prior, value, mask);
            Reg::DataCopy(sum + i * 64U, result, mask);
        }
    }
}
__aicore__ inline void UnpermuteW8A8Pipelined(const TokenUnpermuteConfig& context,
                                             const MoeStageCommonConfig& common, const Params& params)
{
    if constexpr (g_coreType == AIC) return;
    constexpr uint32_t width = 8192;
    // Two BF16 input slots, one FP32 conversion scratch, two FP32 sums and
    // two BF16 output slots. No overlap with the now-retired routing scratch.
    static_assert(163840 <= Catlass::Arch::Ascend950::UB_SIZE);
    const auto range = TilingByJobContext(common.tokenNum, context.job.jobIndex, context.job.totalJobs, 1U);
    LocalTensor<float> temp{TPosition::VECCALC, 32768, width};
    GlobalTensor<bfloat16_t> source, output, shared;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.peermemInfo.combineSendPtr));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.y2GmAddr));
    shared.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(context.sharedOutput));
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    int32_t readyGroup = -1;
    for (uint32_t item = 0; item < range.count; ++item) {
        const uint32_t token = range.start + item, slot = item & 1U;
        const auto outId = slot ? EVENT_ID1 : EVENT_ID0;
        LocalTensor<float> sum{TPosition::VECCALC, 65536 + slot * 32768, width};
        LocalTensor<bfloat16_t> result{TPosition::VECOUT, 131072 + slot * 16384, width};
        for (uint32_t k = 0; k < 2U; ++k) {
            const auto id = k ? EVENT_ID1 : EVENT_ID0;
            LocalTensor<bfloat16_t> input{TPosition::VECIN, k * 16384, width};
            WaitFlag<HardEvent::V_MTE2>(id);
            DataCopy(input, source[(uint64_t(token) * common.topK + k) * common.tokenHiddenDim],
                     common.tokenHiddenDim);
            SetFlag<HardEvent::MTE2_V>(id);
        }
        WaitFlag<HardEvent::MTE3_V>(outId);
        for (uint32_t k = 0; k < common.topK; ++k) {
            const uint32_t inputSlot = k & 1U;
            const auto id = inputSlot ? EVENT_ID1 : EVENT_ID0;
            LocalTensor<bfloat16_t> input{TPosition::VECIN, inputSlot * 16384, width};
            WaitFlag<HardEvent::MTE2_V>(id);
            AccumulateW8A8RouteVF(reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr()),
                                    reinterpret_cast<__ubuf__ bfloat16_t*>(input.GetPhyAddr()),
                                    common.tokenHiddenDim, k == 0);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(id);
            if (k + 2U < common.topK) {
                WaitFlag<HardEvent::V_MTE2>(id);
                DataCopy(input, source[(uint64_t(token) * common.topK + k + 2U) * common.tokenHiddenDim],
                         common.tokenHiddenDim);
                SetFlag<HardEvent::MTE2_V>(id);
            }
        }
        Cast(result, sum, RoundMode::CAST_RINT, common.tokenHiddenDim);
        if (context.sharedOutput) {
            const int32_t group = token / context.sharedDownRows;
            if (context.sharedDownReady && readyGroup != group) {
                WaitUntilGmFlagAtLeast(context.sharedDownReady + group * INT_CACHELINE,
                                       CeilDiv(common.tokenHiddenDim, 256U));
                readyGroup = group;
            }
            LocalTensor<bfloat16_t> input{TPosition::VECIN, 0, width};
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            DataCopy(input, shared[uint64_t(token) * common.tokenHiddenDim], common.tokenHiddenDim);
            SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
            PipeBarrier<PIPE_V>();
            Cast(sum, result, RoundMode::CAST_NONE, common.tokenHiddenDim);
            Cast(temp, input, RoundMode::CAST_NONE, common.tokenHiddenDim);
            PipeBarrier<PIPE_V>();
            Add(sum, sum, temp, common.tokenHiddenDim);
            PipeBarrier<PIPE_V>();
            Cast(result, sum, RoundMode::CAST_RINT, common.tokenHiddenDim);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        SetFlag<HardEvent::V_MTE3>(outId);
        WaitFlag<HardEvent::V_MTE3>(outId);
        DataCopy(output[uint64_t(token) * common.tokenHiddenDim], result, common.tokenHiddenDim);
        SetFlag<HardEvent::MTE3_V>(outId);
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
}
} // namespace MegaMoeImpl
