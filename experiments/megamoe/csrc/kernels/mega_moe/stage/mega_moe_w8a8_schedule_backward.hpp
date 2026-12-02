// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Ordinary full-K tile pipeline. Include inside MegaMoeTrainW8A8.
#pragma once

// Per-producer cache lines. GM tile outputs are disjoint and remain valid
// until the invocation drains, so a monotonic sequence needs no tile ACK.
enum PipelineFlag : uint32_t {
    G1_SEQUENCE = 0,
    ACTIVATION_DONE = 1,
    G2_SEQUENCE = 2,
    DB_SEQUENCE = 3,
    DZ_DONE = 4,
    DX_SEQUENCE = 5,
    WGRAD_READY = 6,
    DW_DONE = 7,
    DX_DP_RETURNED = 8,
    DISPATCH_ROW_READY = 9,
    DISPATCH_EXPERT_DONE = 10,
    D_WGRAD_READY = 11,
    SHARED_CUBE,
    SHARED_VECTOR,
    REPLAY_READY
};

__aicore__ inline uint64_t FusedTrain::FlagAddress(uint32_t section, uint32_t e, uint32_t worker) const
{
    if (section >= SHARED_CUBE) {
        const uint64_t base = RowFlagCount() + uint64_t(a.experts) * (11 * VCores() + DzStripes());
        return a.pipeline + (base + (section - SHARED_CUBE) * GetBlockNum() + worker) * 64;
    }
    const uint64_t index = section == DISPATCH_ROW_READY ? uint64_t(e) * ((a.capacity + 255) / 256) + worker
                                                         : uint64_t(RowFlagCount()) +
                                                               (uint64_t(section == DISPATCH_EXPERT_DONE ? 9
                                                                         : section == D_WGRAD_READY      ? 10
                                                                                                         : section) *
                                                                    a.experts +
                                                                e) *
                                                                   VCores() +
                                                               worker;
    return a.pipeline + index * 64;
}

__aicore__ inline void FusedTrain::PublishFlag(uint32_t section, uint32_t e, uint32_t worker, uint32_t value)
{
    if constexpr (g_coreType == AIC) {
        SetFlag<HardEvent::FIX_S>(7);
        WaitFlag<HardEvent::FIX_S>(7);
    } else {
        SyncFunc<HardEvent::MTE3_S>();
    }
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
    MegaMoeTrainTimerFlagScope publication(timer_, true, section, e, worker, value);
#endif
    WriteGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(FlagAddress(section, e, worker)), int32_t(value));
}

__aicore__ inline void FusedTrain::WaitFlagValue(uint32_t section, uint32_t e, uint32_t worker, uint32_t value)
{
    auto ptr = reinterpret_cast<__gm__ int32_t*>(FlagAddress(section, e, worker));
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
    // Already-ready dependencies have zero blocking time and need no interval.
    if (ReadGmByPassDCache(ptr) >= int32_t(value)) return;
    MegaMoeTrainTimerFlagScope dependency(timer_, false, section, e, worker, value);
#endif
    while (ReadGmByPassDCache(ptr) < int32_t(value)) {
        const uint64_t begin = GetSystemCycle();
        while (GetSystemCycle() - begin < 64) {
        }
    }
}

__aicore__ inline void FusedTrain::WaitWorkers(uint32_t section, uint32_t e, uint32_t count)
{
    for (uint32_t worker = 0; worker < count; ++worker) WaitFlagValue(section, e, worker, 1);
}

// Owner AIV0 lanes produce both dX and dP in the fused MTE path. Publish the
// same phase-1 signal as RankFence after all of those writes retire. AIV1 can
// continue owner SUM and joins all peers at the final storage-reuse fence.
__aicore__ inline void FusedTrain::FenceReturnedDxDp()
{
    const uint32_t worker = VCore() / 2, workers = GetBlockNum();
    PipeBarrier<PIPE_ALL>();
    DataSyncBarrier<MemDsbT::ALL>();
    PublishFlag(DX_DP_RETURNED, 0, worker, 1);
    WaitWorkers(DX_DP_RETURNED, 0, workers);
    for (uint32_t rank = worker; rank < a.world; rank += workers) {
        auto* send = reinterpret_cast<__gm__ int32_t*>(Peer(rank, uint64_t(a.world + a.rank) * 64));
        WriteGmByPassDCache(send, int32_t(a.generation));
    }
    for (uint32_t rank = 0; rank < a.world; ++rank) {
        auto* received = reinterpret_cast<__gm__ int32_t*>(Peer(a.rank, uint64_t(a.world + rank) * 64));
        while (ReadGmByPassDCache(received) < int32_t(a.generation)) {}
    }
    DataSyncBarrier<MemDsbT::ALL>();
}

#include "stage/mega_moe_w8a8_dispatch_backward.hpp"

// In saved mode this cache line is free: the expert-complete flag is used only by recompute.
// A single aligned store publishes the peer-derived visit order to all three stages.
__aicore__ inline void FusedTrain::PrepareWavePlans()
{
    for (uint32_t e = VCore(); e < a.experts; e += VCores()) {
        const uint32_t m = Rows(e);
        if (!m) continue;
        const WavePlan geometry(m, a.ffn, GetBlockNum(), 0, 0);
        const uint32_t chunk = geometry.SelectChunkTiles(ExpertPeerEnds{*this, e}, a.world, 1, 0, a.ranksPerNode);
        const uint32_t selfBegin = SourceRow(e, a.rank);
        WriteGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(FlagAddress(DISPATCH_EXPERT_DONE, e, 0)),
                            (uint64_t(selfBegin) << 32) | chunk);
    }
}

__aicore__ inline FusedTrain::WavePlan FusedTrain::LoadWavePlan(uint32_t e, uint32_t rows,
                                                                uint32_t precedingTiles) const
{
    auto slot = reinterpret_cast<__gm__ uint64_t*>(FlagAddress(DISPATCH_EXPERT_DONE, e, 0));
    uint64_t value;
    do {
        value = ReadGmByPassDCache(slot);
    } while (!value);
    return WavePlan(rows, a.ffn, GetBlockNum(), static_cast<uint32_t>(value >> 32), precedingTiles,
                    static_cast<uint32_t>(value));
}

template <class Visit>
__aicore__ inline void FusedTrain::ForEachExpertPeerRange(uint32_t expert, uint32_t worker, uint32_t workers,
                                                          const Visit& visit) const
{
    MegaMoeImpl::VisitReplayPeerRanges(
        a.world, worker, workers, [&](uint32_t source) __aicore__ { return SourceRow(expert, source); }, visit);
}

__aicore__ inline void FusedTrain::DispatchTiles()
{
    const uint32_t worker = VCore() / 2;
    const uint32_t workers = GetBlockNum();
    const uint32_t parts = (workers + a.world - 1U) / a.world;
    uint32_t ping = 0;
    SyncFunc<HardEvent::MTE3_MTE2>();
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    uint32_t precedingTiles = 0;
    for (uint32_t visit = 0; visit < a.experts; ++visit) {
        const uint32_t e = BackwardExpert(visit);
        const uint32_t m = Rows(e);
        if (a.saveMode == kSaveMxFp8) {
            if (!m) continue;
            const auto plan = LoadWavePlan(e, m, precedingTiles);
            const auto transfer = [&](uint32_t row, uint32_t first, uint32_t count, bool remote) __aicore__ {
                if (timer_) timer_->SetWave(plan.WaveId(row));
                MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIV_BW_DISPATCH, e, first, count);
                DispatchDy(e, first, count, ping, remote);
                AscendC::AtomicAdd(
                    reinterpret_cast<__gm__ int32_t*>(FlagAddress(DISPATCH_ROW_READY, e, row / plan.tileM)),
                    static_cast<int32_t>(count));
            };
            if (a.world <= workers) {
                // Keep a source-local span per lane when each peer has dedicated AIVs.
                // Within that span service the same canonical tile order as dHp.
                for (uint32_t task = worker; task < a.world * parts; task += workers) {
                    const uint32_t source = task / parts;
                    const uint32_t begin = SourceRow(e, source), end = SourceRow(e, source + 1U);
                    const auto band = MegaMoeImpl::GetBalancedTokenRange(end - begin, task % parts, parts);
                    if (!band.count) continue;
                    const uint32_t first = begin + band.start, last = first + band.count;
                    const uint32_t firstTile = first / plan.tileM, lastTile = (last - 1U) / plan.tileM;
                    if (firstTile == lastTile) {
                        transfer(firstTile * plan.tileM, first, band.count, source != a.rank);
                        continue;
                    }
                    for (uint32_t visit = 0; visit < plan.tiles; ++visit) {
                        const uint32_t tile = (plan.pivot + plan.TileOffset(visit)) % plan.tiles;
                        if (tile < firstTile || tile > lastTile) continue;
                        const uint32_t row = tile * plan.tileM;
                        const uint32_t from = row > first ? row : first;
                        const uint32_t to = last - row < plan.tileM ? last : row + plan.tileM;
                        transfer(row, from, to - from, source != a.rank);
                    }
                }
            } else {
                plan.ForEach(worker, [&](uint32_t row, uint32_t rows, uint32_t member, uint32_t owners) __aicore__ {
                    const auto band = MegaMoeImpl::GetBalancedTokenRange(rows, member, owners);
                    if (!band.count) return;
                    const uint32_t first = row + band.start, last = first + band.count - 1;
                    const uint32_t base = Begin(e);
                    const bool remote = uint32_t(I32(a.maps, uint64_t(base + first) * a.mapStride)) != a.rank ||
                                        uint32_t(I32(a.maps, uint64_t(base + last) * a.mapStride)) != a.rank;
                    transfer(row, first, band.count, remote);
                });
            }
            if (timer_) timer_->SetWave(-1);
            precedingTiles += plan.tiles;
        } else {
            MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIV_BW_DISPATCH, e, 0, m);
            ForEachExpertPeerRange(e, worker, workers, [&](uint32_t source, uint32_t first, uint32_t last) __aicore__ {
                DispatchDy(e, first, last - first, ping, source != a.rank);
            });
            PublishFlag(DISPATCH_EXPERT_DONE, e, worker, 1);
        }
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}

__aicore__ inline void FusedTrain::RecomputeGateUp()
{
    for (uint32_t e = 0; e < a.experts; ++e) {
        const uint32_t start = Begin(e), m = Rows(e);
        uint32_t sequence = 0;
        MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_RECOMPUTE, e, 0, m);
        Scheduler scheduler(Catlass::GemmCoord{m, a.ffn, a.hidden}, Catlass::MatrixCoord{256U, 256U});
        for (uint32_t job = GetBlockIdx(); job < scheduler.GetCoreLoops(); job += GetBlockNum()) {
            const auto coord = scheduler.GetBlockCoord(job);

            for (uint32_t half = 0; half < 2; ++half) {
                cubeGemm->Run(
                    MakeParams(Addr(a.xq + uint64_t(start) * a.hidden),
                               Addr(a.w1 + (uint64_t(e) * 2 * a.ffn + half * a.ffn) * a.hidden),
                               Addr(a.sx + uint64_t(start) * (a.hidden / 32)),
                               Addr(a.s1 + (uint64_t(e) * 2 * a.ffn + half * a.ffn) * (a.hidden / 32)),
                               Addr((half ? a.up : a.gate) + uint64_t(start) * a.ffn * 2), m, a.ffn, a.hidden),
                    job, coord.m(), coord.n());
            }
            PublishFlag(G1_SEQUENCE, e, GetBlockIdx(), ++sequence);
        }
    }
}

__aicore__ inline void FusedTrain::ComputeOutputTiles(bool backward)
{
    for (uint32_t e = 0; e < a.experts; ++e) ComputeOutputExpert(backward, e);
}

__aicore__ inline void FusedTrain::ComputeOutputExpert(bool backward, uint32_t e)
{
    WaitWorkers(backward ? DZ_DONE : ACTIVATION_DONE, e, backward ? VCores() : GetBlockNum());
    const uint32_t m = Rows(e), start = Begin(e), k = backward ? 2 * a.ffn : a.ffn;
    MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_DX, e, 0, m);
    const uint64_t qa = (backward ? a.dzq : a.bq) + uint64_t(start) * k;
    const uint64_t sa = (backward ? a.sz : a.sb) + uint64_t(start) * (k / 32);
    const uint64_t qb = (backward ? DgradPlane(e, 0, a.w1b) : a.w2) + uint64_t(e) * a.hidden * k;
    const uint64_t sb = (backward ? DgradPlane(e, 1, a.s1b) : a.s2) + uint64_t(e) * a.hidden * (k / 32);
    Scheduler scheduler(Catlass::GemmCoord{m, a.hidden, k}, Catlass::MatrixCoord{256U, 256U});
    uint32_t sequence = 0;
    for (uint32_t job = GetBlockIdx(); job < scheduler.GetCoreLoops(); job += GetBlockNum()) {
        if (backward && a.balanceMap) replica_.Wait(0, e, scheduler.GetBlockCoord(job).n() + 1);
        cubeGemm->Run(MakeParams(Addr(qa), Addr(qb), Addr(sa), Addr(sb),
                                 Addr(a.packedY + uint64_t(start) * a.hidden * 2), m, a.hidden, k),
                      job);
#ifdef DEEPEP_MEGAMOE_UDMA
        if (backward && (a.udmaStages & MegaMoeTransport::BackwardCombine)) {
            SetFlag<HardEvent::FIX_S>(7);
            WaitFlag<HardEvent::FIX_S>(7);
            // The second word in each zeroed M-block cache line counts completed dX columns.
            const uint32_t tile = scheduler.GetBlockCoord(job).m();
            auto* counters = reinterpret_cast<__gm__ int32_t*>(FlagAddress(DISPATCH_ROW_READY, e, tile));
            AscendC::AtomicAdd(counters + 1, int32_t(1));
            continue;
        }
#endif
        PublishFlag(backward ? DX_SEQUENCE : G2_SEQUENCE, e, GetBlockIdx(), ++sequence);
    }
}

__aicore__ inline bool FusedTrain::SendNextDxTile(uint32_t& visit, uint32_t& sequence, bool wait)
{
    const uint32_t worker = VCore() / 2;
#ifdef DEEPEP_MEGAMOE_UDMA
    if (a.udmaStages & MegaMoeTransport::BackwardCombine) {
        while (visit < a.experts) {
            const uint32_t expert = BackwardExpert(visit);
            const uint32_t row = sequence * 256, m = Rows(expert);
            if (row >= m) {
                ++visit;
                sequence = 0;
                continue;
            }
            const uint32_t rows = m - row < 256 ? m - row : 256;
            const auto band = MegaMoeImpl::GetBalancedTokenRange(rows, worker, GetBlockNum());
            if (band.count) {
                auto* counters = reinterpret_cast<__gm__ int32_t*>(FlagAddress(DISPATCH_ROW_READY, expert, sequence));
                const int32_t columns = (a.hidden + 255) / 256;
                while (ReadGmByPassDCache(counters + 1) < columns) {
                    if (!wait) return false;
                }
                MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIV_BW_COMBINE, expert, row + band.start,
                                                    band.count);
                SendDxRows(Begin(expert) + row + band.start, band.count);
            }
            ++sequence;
            return true;
        }
        return false;
    }
#endif
    while (visit < a.experts) {
        const uint32_t expert = BackwardExpert(visit);
        Scheduler scheduler(Catlass::GemmCoord{Rows(expert), a.hidden, 2 * a.ffn}, Catlass::MatrixCoord{256U, 256U});
        const uint32_t job = worker + sequence * GetBlockNum();
        if (job >= scheduler.GetCoreLoops()) {
            ++visit;
            sequence = 0;
            continue;
        }
        if (wait) {
            WaitFlagValue(DX_SEQUENCE, expert, worker, sequence + 1);
        } else if (ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(FlagAddress(DX_SEQUENCE, expert, worker))) <=
                   static_cast<int32_t>(sequence)) {
            return false;
        }
        const auto coord = scheduler.GetBlockCoord(job);
        const auto shape = scheduler.GetActualBlockShape(coord);
        MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIV_BW_COMBINE, expert, coord.m() * 256,
                                            shape.m(), coord.n() * 256);
        SendTile(expert, coord.m() * 256, coord.n() * 256, shape.m(), shape.n());
        ++sequence;
        return true;
    }
    return false;
}

__aicore__ inline Gemm::Params FusedTrain::MakeDw2Params(uint32_t e, uint32_t k) const
{
    const uint32_t before = PadBegin(e);
    return MakeParams(Addr(a.dt + uint64_t(before) * a.hidden), Addr(a.bt + uint64_t(before) * a.ffn),
                      Addr(a.sdt + uint64_t(before / 32) * a.hidden), Addr(a.sbt + uint64_t(before / 32) * a.ffn),
                      GradientOutput(e, 1), a.hidden, a.ffn, k);
}

__aicore__ inline bool FusedTrain::CanBorrowDw2(uint32_t visit)
{
    // The token-axis dY and Hp planes are immutable after every producer publishes.
    // This Cube owns the same output tiles when it resumes dW2 in the normal phase.
    const uint32_t jobs = ((a.hidden + 255) / 256) * ((a.ffn + 255) / 256);
    while (dw2DonorVisit_ < visit) {
        const uint32_t donor = BackwardExpert(dw2DonorVisit_);
        if (dw2Job_ < jobs) {
            while (dw2Producers_ < GetBlockNum()) {
                auto ready = reinterpret_cast<__gm__ int32_t*>(FlagAddress(D_WGRAD_READY, donor, dw2Producers_));
                if (ReadGmByPassDCache(ready) < 1) return false;
                ++dw2Producers_;
            }
            if (Rows(donor)) return true;
        }
        ++dw2DonorVisit_;
        dw2Job_ = GetBlockIdx();
        dw2Producers_ = 0;
    }
    return false;
}

__aicore__ inline bool FusedTrain::CanBorrowSharedGradient()
{
    if (!borrowShared_ || sharedGradientJob_ == MegaMoeSharedBF16::kSharedMxGradientJobs) return false;
    while (sharedProducersReady_ < GetBlockNum()) {
        auto* flag = reinterpret_cast<__gm__ int32_t*>(FlagAddress(SHARED_VECTOR, 0, sharedProducersReady_));
        if (ReadGmByPassDCache(flag) < 2) return false;
        ++sharedProducersReady_;
    }
    return true;
}

__aicore__ inline void FusedTrain::RunSharedGradient()
{
    // Shared and routed tiles use the same L1 and event credits. Retire the
    // preceding routed tile before the full shared projection resets MMAD.
    PipeBarrier<PIPE_ALL>();
    const uint32_t job = sharedGradientJob_++;
    MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_SHARED_MX_GRAD, 0, job, 1);
    MegaMoeSharedBF16::BackwardMxProjection(a.shared, *cubeGemm, job);
    if (sharedGradientJob_ == MegaMoeSharedBF16::kSharedMxGradientJobs)
        PublishFlag(SHARED_CUBE, 0, GetBlockIdx(), 2);
}

__aicore__ inline void FusedTrain::WaitDhpInput(uint32_t visit, uint32_t row, uint32_t rows)
{
    const uint32_t e = BackwardExpert(visit);
    auto ready = reinterpret_cast<__gm__ int32_t*>(FlagAddress(DISPATCH_ROW_READY, e, row / WavePlan::tileM));
    for (;;) {
        bool runShared = false;
        {
            MegaMoeTrainTimerPassiveScope wait(timer_, MegaMoeTrainTimer::AIC_BW_DHP_WAIT, e, row, rows);
            while (ReadGmByPassDCache(ready) < static_cast<int32_t>(rows)) {
                if (CanBorrowDw2(visit)) break;
                runShared = CanBorrowSharedGradient();
                if (runShared) break;
                const uint64_t start = GetSystemCycle();
                while (GetSystemCycle() - start < 64) {
                }
            }
        }
        if (ReadGmByPassDCache(ready) >= static_cast<int32_t>(rows)) return;
        if (runShared) {
            RunSharedGradient();
            continue;
        }
        const uint32_t donor = BackwardExpert(dw2DonorVisit_);
        const uint32_t k = (Rows(donor) + 63) / 64 * 64;
        const auto params = MakeDw2Params(donor, k);
        Scheduler scheduler(params.problemShape, Catlass::MatrixCoord{256U, 256U});
        const auto coord = WeightBlockCoord(params.problemShape, dw2Job_), shape = scheduler.GetActualBlockShape(coord);
        MegaMoeTrainTimerPassiveScope tile(timer_, MegaMoeTrainTimer::AIC_BW_DW2, donor, coord.m() * 256, shape.m(),
                                           coord.n() * 256, 256, 256, k, shape.n());
        RunGradientJob(params, dw2Job_, donor, 1);
        SetFlag<HardEvent::FIX_S>(7);
        WaitFlag<HardEvent::FIX_S>(7);
        dw2Job_ += GetBlockNum();
    }
}

__aicore__ inline void FusedTrain::ComputeDBTiles()
{
    const uint32_t workers = GetBlockNum();
    dw2Job_ = GetBlockIdx();
    uint32_t precedingTiles = 0;
    for (uint32_t visit = 0; visit < a.experts; ++visit) {
        const uint32_t e = BackwardExpert(visit);
        const uint32_t m = Rows(e);
        if (!m) continue;
        const auto params = MakeParams(Addr(DqData(e)), Addr(DgradPlane(e, 2, a.w2b) + uint64_t(e) * a.ffn * a.hidden), Addr(DqScale(e)),
                                       Addr(DgradPlane(e, 3, a.s2b) + uint64_t(e) * a.ffn * (a.hidden / 32)),
                                       Addr(a.db + uint64_t(Begin(e)) * a.ffn * 2), m, a.ffn, a.hidden);
        uint32_t sequence = 0;
        if (a.saveMode == kSaveMxFp8) {
            const auto plan = LoadWavePlan(e, m, precedingTiles);
            const uint32_t cols = (a.ffn + 255) / 256;
            const uint32_t start = uint64_t(precedingTiles) * cols % workers;
            plan.ForEachDhpRow(GetBlockIdx(), cols, start,
                               [&](uint32_t row, uint32_t rows, uint32_t firstCol, uint32_t) __aicore__ {
                                   if (timer_) timer_->SetWave(plan.WaveId(row));
                                   WaitDhpInput(visit, row, rows);
                                   MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_DHP, e, row,
                                                                       rows, firstCol * 256);
                                   for (uint32_t n = firstCol; n < cols; n += workers) {
                                       if (a.balanceMap) replica_.Wait(1, e, n + 1);
                                       cubeGemm->Run(params, 0, row / plan.tileM, n);
                                       // Release the first tile immediately, then fence pairs as in the original
                                       // handoff.
                                       if (++sequence & 1U) PublishFlag(DB_SEQUENCE, e, GetBlockIdx(), sequence);
                                   }
                               });
            if (sequence && !(sequence & 1U)) PublishFlag(DB_SEQUENCE, e, GetBlockIdx(), sequence);
            if (timer_) timer_->SetWave(-1);
            precedingTiles += plan.tiles;
        } else {
            {
                MegaMoeTrainTimerPassiveScope wait(timer_, MegaMoeTrainTimer::AIC_BW_DHP_WAIT, e, 0, m);
                WaitWorkers(DISPATCH_EXPERT_DONE, e, workers);
            }
            Scheduler scheduler(params.problemShape, Catlass::MatrixCoord{256U, 256U});
            const uint32_t jobs = scheduler.GetCoreLoops();
            MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_DHP, e, 0,
                                                GetBlockIdx() < jobs ? m : 0);
            for (uint32_t job = GetBlockIdx(); job < jobs; job += workers) {
                if (a.balanceMap) replica_.Wait(1, e, scheduler.GetBlockCoord(job).n() + 1);
                cubeGemm->Run(params, job);
                PublishFlag(DB_SEQUENCE, e, GetBlockIdx(), ++sequence);
            }
        }
    }
}

__aicore__ inline void FusedTrain::ConsumeGradientTile(uint32_t e, uint32_t row, uint32_t rows, uint32_t col,
                                                       uint32_t columns)
{
    if (!rows) return;
    MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIV_BW_SWIGLU_GRAD, e, row, rows, col, 128);
    GradientTile(e, row, col, rows, columns);
    SyncFunc<HardEvent::MTE3_S>();
    // Each AIV owns complete token-quantization groups, including the expert tail.
    LocalTensor<bfloat16_t> dGate{TPosition::VECIN, 0, 32768};
    LocalTensor<bfloat16_t> dUp{TPosition::VECIN, 65536, 32768};
    TokenQuantUb(dGate, columns, a.zt, a.szt, 2 * a.ffn, e, row, col, rows, columns);
    TokenQuantUb(dUp, columns, a.zt, a.szt, 2 * a.ffn, e, row, col + a.ffn, rows, columns);
    SyncFunc<HardEvent::MTE3_S>();
    if (DzStripes()) AscendC::AtomicAdd(DzStripeReady(e, col / 256), static_cast<int32_t>(rows));
}

__aicore__ inline void FusedTrain::ConsumeGradientTiles(uint32_t& combineExpert, uint32_t& combineSequence,
                                                        bool replayPerExpert)
{
    const uint32_t worker = VCore() / 2, sub = VCore() % 2, workers = GetBlockNum();
    uint32_t precedingTiles = 0;
    for (uint32_t visit = 0; visit < a.experts; ++visit) {
        const uint32_t e = BackwardExpert(visit);
        const uint32_t m = Rows(e);
        uint32_t sequence = 0;
        const auto consume = [&](uint32_t row, uint32_t extent, uint32_t col, uint32_t columns) __aicore__ {
            WaitFlagValue(DB_SEQUENCE, e, worker, ++sequence);
            const uint32_t remaining = extent > sub * 128 ? extent - sub * 128 : 0;
            ConsumeGradientTile(e, row + sub * 128, remaining < 128 ? remaining : 128, col, columns);
        };
        if (a.saveMode == kSaveMxFp8 && m) {
            const auto plan = LoadWavePlan(e, m, precedingTiles);
            const uint32_t cols = (a.ffn + 255) / 256;
            plan.ForEachDhpRow(worker, cols, uint64_t(precedingTiles) * cols % workers,
                               [&](uint32_t row, uint32_t extent, uint32_t firstCol, uint32_t) __aicore__ {
                                   if (timer_) timer_->SetWave(plan.WaveId(row));
                                   for (uint32_t n = firstCol; n < cols; n += workers) {
                                       const uint32_t width = a.ffn - n * 256;
                                       consume(row, extent, n * 256, width < 256 ? width : 256);
                                   }
                               });
            if (timer_) timer_->SetWave(-1);
            precedingTiles += plan.tiles;
        } else if (m) {
            Scheduler scheduler(Catlass::GemmCoord{m, a.ffn, a.hidden}, Catlass::MatrixCoord{256U, 256U});
            for (uint32_t job = worker; job < scheduler.GetCoreLoops(); job += workers) {
                const auto c = scheduler.GetBlockCoord(job), shape = scheduler.GetActualBlockShape(c);
                consume(c.m() * 256, shape.m(), c.n() * 256, shape.n());
            }
        }
        PublishFlag(DZ_DONE, e, VCore(), 1);
        // SwiGLUGrad reads the saved activation and p. Only token-axis X
        // quantization needs the incoming BF16 rows from every replay producer.
        if (sub == 0) {
            if (replayPerExpert) {
                for (uint32_t producer = 0; producer < workers; ++producer) {
                    WaitFlagValue(REPLAY_READY, 0, producer, visit + 1);
                }
            }
            PrepareXExpert(e, false);
        } else {
            if (replayPerExpert) {
                if (m) {
                    MegaMoeTrainTimerPassiveScope replay(timer_, MegaMoeTrainTimer::AIV_BW_DISPATCH, e, 0, m,
                                                         UINT32_MAX, 256, 256, 0, 0, 0x2000);
                    ReplaySourceRows(worker, workers, e);
                }
                PublishFlag(REPLAY_READY, 0, worker, visit + 1);
            }
            PrepareDExpert(e);
        }
        // Try one ready unit between experts; the blocking tail resumes at the same cursor.
        if (OwnsDxCombine()) SendNextDxTile(combineExpert, combineSequence, false);
    }
}

__aicore__ inline void FusedTrain::PrepareDExpert(uint32_t e)
{
    const uint32_t worker = VCore() / 2, workers = GetBlockNum(), m = Rows(e);
    if (a.saveMode == kSaveNone) {
        WaitWorkers(DISPATCH_EXPERT_DONE, e, workers);
    } else {
        for (uint32_t row = 0; row < m; row += 256) {
            const uint32_t rows = m - row < 256 ? m - row : 256;
            WaitFlagValue(DISPATCH_ROW_READY, e, row / 256, rows);
        }
    }
    if (a.dispatchBf16)
        TokenQuantRange(a.deff, a.dt, a.sdt, a.hidden, worker, workers, e);
    else
        RequantizeToken(0, 0, a.dt, a.sdt, a.hidden, worker, workers, e, true);
    // dW2 also consumes Hp, and dX will overwrite the dHp input after publication.
    WaitWorkers(DZ_DONE, e, VCores());
    PublishFlag(D_WGRAD_READY, e, worker, 1);
}

// Prioritize the partial dW1s that unblock an owner. The same cursor is used
// for borrowed Cube tiles and the final drain, so no tile runs twice.
__aicore__ inline void FusedTrain::SelectDw1Expert()
{
    if (!a.balanceMap) return;
    for (;;) {
        if (dw1Expert_ == a.experts) {
            if (!priorityDw1_) return;
            priorityDw1_ = false;
            dw1Expert_ = 0;
        }
        const bool shared = dw1Expert_ >= a.experts / 2 || gradientTiles_.SharedHome(dw1Expert_);
        if (shared == priorityDw1_) return;
        ++dw1Expert_;
    }
}

// Cursor state is private to each Cube. Ready flags are immutable until the
// invocation drains; remember validated producers rather than rescanning them.
__aicore__ inline bool FusedTrain::CanRunReadyDw1Tile()
{
    while (dw1Expert_ < a.experts) {
        const uint32_t rows = Rows(dw1Expert_);
        if (rows) {
            Scheduler scheduler(Catlass::GemmCoord{2 * a.ffn, a.hidden, (rows + 63) / 64 * 64},
                                Catlass::MatrixCoord{256U, 256U});
            if (dw1Job_ < scheduler.GetCoreLoops()) {
                if (DzStripes()) {
                    const uint32_t stripe = WeightBlockCoord(
                        Catlass::GemmCoord{2 * a.ffn, a.hidden, (rows + 63) / 64 * 64}, dw1Job_).m() % DzStripes();
                    if (ReadGmByPassDCache(DzStripeReady(dw1Expert_, stripe)) < static_cast<int32_t>(rows))
                        return false;
                } else {
                    while (dw1GradReady_ < VCores()) {
                        if (ReadGmByPassDCache(
                                reinterpret_cast<__gm__ int32_t*>(FlagAddress(DZ_DONE, dw1Expert_, dw1GradReady_))) < 1)
                            return false;
                        ++dw1GradReady_;
                    }
                }
                while (dw1XReady_ < GetBlockNum()) {
                    if (ReadGmByPassDCache(
                            reinterpret_cast<__gm__ int32_t*>(FlagAddress(WGRAD_READY, dw1Expert_, dw1XReady_))) < 1)
                        return false;
                    ++dw1XReady_;
                }
                return true;
            }
        }
        ++dw1Expert_;
        SelectDw1Expert();
        dw1Job_ = GetBlockIdx();
        dw1GradReady_ = 0;
        dw1XReady_ = 0;
    }
    return false;
}

__aicore__ inline Gemm::Params FusedTrain::MakeDw1Params(uint32_t expert, uint32_t k) const
{
    const uint32_t before = PadBegin(expert);
    return MakeParams(Addr(a.zt + uint64_t(before) * 2 * a.ffn), Addr(a.xt + uint64_t(before) * a.hidden),
                      Addr(a.szt + uint64_t(before / 32) * 2 * a.ffn), Addr(a.sxt + uint64_t(before / 32) * a.hidden),
                      GradientOutput(expert, 0), 2 * a.ffn, a.hidden, k);
}

__aicore__ inline void FusedTrain::RunReadyDw1Tile()
{
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
    MegaMoeTrainTimerRestoreTask restoreBorrower(timer_);
#endif
    const uint32_t e = dw1Expert_, k = (Rows(e) + 63) / 64 * 64;
    uint32_t row = 0, column = 0, rows = 0, columns = 0;
    if (timer_ != nullptr) {
        Scheduler scheduler(Catlass::GemmCoord{2 * a.ffn, a.hidden, k}, Catlass::MatrixCoord{256U, 256U});
        const auto coord = WeightBlockCoord(Catlass::GemmCoord{2 * a.ffn, a.hidden, k}, dw1Job_);
        const auto shape = scheduler.GetActualBlockShape(coord);
        row = coord.m() * 256;
        column = coord.n() * 256;
        rows = shape.m();
        columns = shape.n();
    }
    MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_DW1, e, row, rows, column, 256, 256, k,
                                        columns);

    RunGradientJob(MakeDw1Params(e, k), dw1Job_, e, 0);
    SetFlag<HardEvent::FIX_S>(7);
    WaitFlag<HardEvent::FIX_S>(7);

    dw1Job_ += GetBlockNum();
}

__aicore__ inline void FusedTrain::WaitDw2InputsWithDw1(uint32_t e)
{
    for (uint32_t worker = 0; worker < GetBlockNum(); ++worker) {
        auto ptr = reinterpret_cast<__gm__ int32_t*>(FlagAddress(D_WGRAD_READY, e, worker));
        while (ReadGmByPassDCache(ptr) < 1) {
            if (CanRunReadyDw1Tile()) {
                RunReadyDw1Tile();

            } else {
                const uint64_t begin = GetSystemCycle();
                while (GetSystemCycle() - begin < 64) {
                }
            }
        }
    }
}

__aicore__ inline void FusedTrain::ComputeEarlyDw2()
{
    // Every Cube observes all D_WGRAD_READY producers before writing dX.
    // Those producers retire all dB readers and dq/sd -> dt/sdt transfers.
    // dW2 reads separate dt/sdt: no extra all-Cube retirement fence is needed
    // when this expert's dq/sd band becomes BF16 packedY. Other bands persist.
    for (uint32_t visit = 0; visit < a.experts; ++visit) {
        const uint32_t e = BackwardExpert(visit);
        const uint32_t rows = Rows(e);
        if (rows) {
            WaitDw2InputsWithDw1(e);
            const uint32_t k = (rows + 63) / 64 * 64;
            const bool partial = visit == dw2DonorVisit_ && dw2Job_ != GetBlockIdx();
            const uint32_t jobs = ((a.hidden + 255) / 256) * ((a.ffn + 255) / 256);
            if (visit >= dw2DonorVisit_ && (!partial || dw2Job_ < jobs)) {
                const auto params = MakeDw2Params(e, k);
                MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_DW2, e, 0, a.hidden,
                                                    static_cast<uint32_t>(-1), 256, 256, k, a.ffn);
                if (a.balanceMap) {
                    const uint32_t first = partial ? dw2Job_ : GetBlockIdx();
                    for (uint32_t job = first; job < jobs; job += GetBlockNum()) RunGradientJob(params, job, e, 1);
                } else if (partial) {
#if DEEPEP_MEGAMOE_W8A8_WEIGHT_ORDER || DEEPEP_MEGAMOE_W8A8_PERSISTENT_WGRAD
                    cubeGemm->RunWeightRange(params, dw2Job_);
#else
                    for (uint32_t job = dw2Job_; job < jobs; job += GetBlockNum()) cubeGemm->Run(params, job);
#endif
                } else {
#if DEEPEP_MEGAMOE_W8A8_WEIGHT_ORDER || DEEPEP_MEGAMOE_W8A8_PERSISTENT_WGRAD
                    cubeGemm->RunWeightRange(params, GetBlockIdx());
#else
                    cubeGemm->Run(params);
#endif
                }
                SetFlag<HardEvent::FIX_S>(7);
                WaitFlag<HardEvent::FIX_S>(7);
            }
        }
        // Publishing dW2 alone leaves the owner waiting for dW1 behind every
        // local dX. Service ready replica or shared-home dW1 jobs using the
        // same cursor as the opportunistic borrower and final weight phase.
        if (a.balanceMap && a.shared.mxDy.data && a.saveMode == kSaveMxFp8 && a.replaySourceX &&
            !UsesBackwardUdma() && rows && (e >= a.experts / 2 || gradientTiles_.SharedHome(e))) {
            while (priorityDw1_) {
                if (!CanRunReadyDw1Tile() || !priorityDw1_) break;
                RunReadyDw1Tile();
            }
        }
        ComputeOutputExpert(true, e);
    }
}

__aicore__ inline void FusedTrain::PrepareXExpert(uint32_t e, bool forward)
{
    const uint32_t worker = VCore() / 2, workers = GetBlockNum();
    if (forward) {
        WaitWorkers(DISPATCH_EXPERT_DONE, e, workers);
    }

    if (a.replayRows && a.dispatchBf16) {
        TokenQuantRange(a.replayRows, a.xt, a.sxt, a.hidden, worker, workers, e);
    } else if (!a.tokenXProvided) {
        // Original three-tensor callback supplies only H-axis X.
        RequantizeToken(a.xq, a.sx, a.xt, a.sxt, a.hidden, worker, workers, e);
    }
    // Includes MTE3 completion, including empty/idle workers. Existing flag
    // space is per expert; backward entry clears forward's control state.
    PublishFlag(WGRAD_READY, e, worker, 1);
}

__aicore__ inline void FusedTrain::ComputeWgrad()
{
    // dX has already waited for every producer's dZ. Drain the remaining
    // disjoint output tiles in expert order, waiting once for X and once for FIX.
    for (; dw1Expert_ < a.experts; ++dw1Expert_, SelectDw1Expert(), dw1Job_ = GetBlockIdx()) {
        const uint32_t rows = Rows(dw1Expert_);
        if (!rows) continue;
        const uint32_t k = (rows + 63U) / 64U * 64U;
        Scheduler scheduler(Catlass::GemmCoord{2U * a.ffn, a.hidden, k}, Catlass::MatrixCoord{256U, 256U});
        if (dw1Job_ >= scheduler.GetCoreLoops()) continue;
        WaitWorkers(WGRAD_READY, dw1Expert_, GetBlockNum());
        const auto params = MakeDw1Params(dw1Expert_, k);
        MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_DW1, dw1Expert_, 0U, 2U * a.ffn);
#if DEEPEP_MEGAMOE_W8A8_PERSISTENT_WGRAD
        if (!a.balanceMap && a.world == 8 && a.tokens == 4096 && a.hidden == 7168 && a.ffn == 2560 && a.experts == 8) {
            cubeGemm->RunWeightRange(params, dw1Job_);
            dw1Job_ = scheduler.GetCoreLoops();
        } else
#endif
        {
            for (; dw1Job_ < scheduler.GetCoreLoops(); dw1Job_ += GetBlockNum())
                RunGradientJob(params, dw1Job_, dw1Expert_, 0);
        }
        SetFlag<HardEvent::FIX_S>(7);
        WaitFlag<HardEvent::FIX_S>(7);
    }
    PublishFlag(DW_DONE, 0, GetBlockIdx(), 1);
}

__aicore__ inline void FusedTrain::PrepareSharedGradientInputs()
{
    const auto& s = a.shared;
    const uint32_t worker = VCore() / 2, workers = GetBlockNum();
    if (s.quantizeBackwardTokens) {
        MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIV_BW_SHARED_TOKEN_QUANT, 0, 0, s.m);
        // The shared dHp uses H-axis dY, so this work can run while the
        // Cubes compute dHp. SHARED_VECTOR=2 publishes the token operands.
        TokenQuantRows(s.x, s.mxXToken.data, s.mxXToken.scale, s.h, worker, workers, s.m, 0, 0);
        PipeBarrier<PIPE_ALL>();
        TokenQuantRows(s.dy, s.mxDyToken.data, s.mxDyToken.scale, s.h, worker, workers, s.m, 0, 0);
        PipeBarrier<PIPE_ALL>();
    }
    WaitWorkers(SHARED_CUBE, 0, workers);
    MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIV_BW_SHARED_SWIGLU);
    MegaMoeSharedBF16::Activation<true>(s, worker, workers);
    if (s.mxDy.data) {
        PublishFlag(SHARED_VECTOR, 0, worker, 1);
        WaitWorkers(SHARED_VECTOR, 0, workers);
        MegaMoeSharedBF16::QuantizeFeatures(s.dz, s.mxDz, 2 * s.m, s.f, worker, workers);
        TokenQuantRows(s.activation, s.mxActivationToken.data, s.mxActivationToken.scale, s.f, worker, workers, s.m, 0,
                       0);
        const uint32_t pad = (s.m + 63) / 64 * 64;
        for (uint32_t i = 0; i < 2; ++i) {
            auto dst = MegaMoeSharedBF16::Offset(s.mxDzToken, uint64_t(i) * s.f * pad);
            TokenQuantRows(s.dz + uint64_t(i) * s.m * s.f * 2, dst.data, dst.scale, s.f, worker, workers, s.m, 0, 0);
        }
    }
    PublishFlag(SHARED_VECTOR, 0, worker, 2);
}

__aicore__ inline void FusedTrain::BackwardPipeline()
{
    if (a.balanceMap) {
        GM_ADDR windows[MegaMoeBalance::kMaxWorld];
        for (uint32_t rank = 0; rank < a.world; ++rank) windows[rank] = Peer(rank, 0);
        replica_.Bind(Addr(a.replica));
        replica_.timer = timer_;
        gradientTiles_.Init(Addr(a.balanceMap), a.balanceOffset, a.experts / 2, windows, a.rank, a.world,
                            a.experts, a.hidden, a.ffn);
        if constexpr (g_coreType == AIV) {
            if (VCore() == 0) {
                GlobalTensor<int32_t> ends;
                ends.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(a.offsets) + 1);
                gradientTiles_.Begin(ends, true, a.capacity, a.balanceEpoch);
            }
        }
    }
    const bool shared = a.shared.w1 != 0;
    // Routed dHp consumes dY; it can run during shared activation preparation
    // with either source replay or an already prepared expert-side X.
    const bool overlapRoutedDhp =
        shared && a.shared.mxDy.data && a.saveMode == kSaveMxFp8 && (a.replaySourceX || !a.replayRows);
    if (a.balanceMap && overlapRoutedDhp && a.replaySourceX && !UsesBackwardUdma() &&
        Begin(a.experts / 2) < Total()) firstBackwardExpert_ = a.experts / 2;
    const bool startFromSavedX = a.saveMode == kSaveNone && !a.replayRows && !a.replaySourceX && !shared;
    if constexpr (g_coreType == AIV) {
        const uint64_t flags = RowFlagCount() + uint64_t(a.experts) * (11 * VCores() + DzStripes());
        Zero(a.pipeline, (flags + (shared ? 3 * GetBlockNum() : 0)) * 64);
    }
    // Once cleared, each shared producer publishes only its own cache line.
    if (shared) MegaMoeSharedBF16::Fence();
    if constexpr (g_coreType == AIV) {
        if (startFromSavedX) VectorPublish();
        {
            MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIV_BW_GATHER);
            PublishDy();
        }
        RankFence(0);
        const bool splitReplicaWeights =
            a.balanceMap && overlapRoutedDhp && a.replaySourceX && !UsesBackwardUdma();
        const auto pullWeights = [&](uint32_t matrix) __aicore__ {
            GM_ADDR windows[MegaMoeBalance::kMaxWorld];
            for (uint32_t r = 0; r < a.world; ++r) windows[r] = Peer(r, 0);
            replica_.Pull(windows, a.balanceOffset, a.rank, a.hidden, a.ffn, Addr(a.w1b), Addr(a.s1b),
                          Addr(a.w2b), Addr(a.s2b), 0, true, matrix, 16384);
        };
        // dHp needs W2.T and dY. Let its dispatch lane start as soon as W2
        // is visible. W1.T is only needed by dX, after shared grad preparation.
        if (a.balanceMap && VCore() % 2) pullWeights(splitReplicaWeights ? 1 : 2);
        if (a.saveMode == kSaveMxFp8) PrepareWavePlans();
        const uint32_t worker = VCore() / 2;
        // Routed dHp needs dY alone. Feed it while the other lane prepares shared gradients.
        if (overlapRoutedDhp && VCore() % 2) DispatchTiles();
        if (VCore() % 2) {
            if (!overlapRoutedDhp &&
                (a.replaySourceX || (a.replayRows && (a.saveMode == kSaveNone || !a.dispatchBf16)))) {
                PrepareRawRows(worker, GetBlockNum());
            }
            if (shared && !overlapRoutedDhp) PublishFlag(REPLAY_READY, 0, worker, 1);
        } else if (shared) {
            PrepareSharedGradientInputs();
            if (splitReplicaWeights) pullWeights(0);
        }
        if (!shared && !startFromSavedX) VectorPublish();
        if (!overlapRoutedDhp && VCore() % 2) DispatchTiles();
        if (shared && (a.replayRows || a.replaySourceX) && !overlapRoutedDhp)
            WaitWorkers(REPLAY_READY, 0, GetBlockNum());
        uint32_t combineExpert = 0, combineSequence = 0;
        ConsumeGradientTiles(combineExpert, combineSequence, overlapRoutedDhp && a.replaySourceX);
        const bool splitOwner = a.balanceMap && gradientTiles_.sharedHomes;
        const bool ownerLane = splitOwner && !OwnsDxCombine();
        // In the fused MTE path both lanes have already published every dZ/X/dY
        // input needed by the Cubes. Assign dP to the dX lane on owner ranks so
        // its sister can continuously service newly published gradient tiles.
        const bool earlyOwner = splitOwner && overlapRoutedDhp && a.replaySourceX && !UsesBackwardUdma();
        // Every DZ/X/dY consumer has published its per-expert readiness on this
        // lane. Owner dW2 depends only on the participating FIX tiles and epoch;
        // its sister lane can still be returning dX across the fabric.
        MegaMoeBalance::GradientTiles::OwnerDrain drain;
        if (ownerLane) {
            gradientTiles_.StartDrain(drain, VCore() / 2, GetBlockNum(), Addr(a.dw1), Addr(a.dw2), true);
            // Return to dP and the rank handshake as soon as every queue stalls.
            gradientTiles_.DrainReady(drain, GetBlockNum(), earlyOwner, timer_);
        }
        if (OwnsDxCombine()) {
            while (SendNextDxTile(combineExpert, combineSequence, true)) {
            }
        }
        // Each Vector lane publishes DZ_DONE in expert order. The final
        // publication proves every dHp tile is available for the existing
        // reduction, while a different lane can still be sending dX.
        const bool splitDxAndDp = a.saveMode == kSaveMxFp8;
        if (earlyOwner ? OwnsDxCombine() : (!splitDxAndDp || !OwnsDxCombine())) {
            WaitWorkers(DZ_DONE, BackwardExpert(a.experts - 1), VCores());
            MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIV_BW_DP_REDUCE);
            // The other AIV can reduce and return dP while the sending lane drains dX.
            ComputeDp(splitDxAndDp ? VCore() / 2 : VCore(), splitDxAndDp ? GetBlockNum() : VCores());
        }

        for (uint32_t e = 0; e < a.experts; ++e)
            // A replicated empty home is initialized by SumTile from zero.
            // A separate late zero would race the early owner dW2 write.
            if (!Rows(e) && (!a.balanceMap || (e < a.experts / 2 && !gradientTiles_.SharedHome(e)))) {
                Zero(a.dw1 + uint64_t(e) * 2 * a.ffn * a.hidden * 2, uint64_t(2 * a.ffn) * a.hidden * 2);
                Zero(a.dw2 + uint64_t(e) * a.hidden * a.ffn * 2, uint64_t(a.hidden) * a.ffn * 2);
            }

        if (earlyOwner) {
            if (!ownerLane) FenceReturnedDxDp();
        } else {
            RankFence(1);
        }
        if (ownerLane) {
            if (!earlyOwner) gradientTiles_.DrainReady(drain, GetBlockNum(), true, timer_);
        } else {
            if (shared) {
                for (uint32_t i = 0; i < GetBlockNum(); ++i) WaitFlagValue(SHARED_CUBE, 0, i, 2);
            }
            MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIV_BW_UNPERMUTE);
            CombinePipelined(true, splitOwner ? VCore() / 2 : VCore(), splitOwner ? GetBlockNum() : VCores());
        }
        RankFence(2);
        WaitWorkers(DW_DONE, 0, GetBlockNum());
        VectorPublish();
    } else {
        if (shared) {
            {
                MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIC_BW_SHARED_INPUTS);
                MegaMoeSharedBF16::BackwardInputs(a.shared, *cubeResource_);
            }
            PublishFlag(SHARED_CUBE, 0, GetBlockIdx(), 1);
            borrowShared_ = overlapRoutedDhp && a.balanceMap && a.replaySourceX && !UsesBackwardUdma();
            if (overlapRoutedDhp) {
                KernelGemm routedGemm(*cubeResource_);
                cubeGemm = &routedGemm;
                ComputeDBTiles();
                if (borrowShared_) {
                    for (uint32_t i = sharedProducersReady_; i < GetBlockNum(); ++i)
                        WaitFlagValue(SHARED_VECTOR, 0, i, 2);
                    while (sharedGradientJob_ < MegaMoeSharedBF16::kSharedMxGradientJobs) RunSharedGradient();
                }
                cubeGemm = nullptr;
            }
            if (!borrowShared_) {
                for (uint32_t i = 0; i < GetBlockNum(); ++i) WaitFlagValue(SHARED_VECTOR, 0, i, 2);
                MegaMoeSharedBF16::BackwardGradients(a.shared, *cubeResource_, timer_);
                PublishFlag(SHARED_CUBE, 0, GetBlockIdx(), 2);
            }
        }
        KernelGemm routedGemm(*cubeResource_);
        cubeGemm = &routedGemm;
        if (!shared)
            CubeWait();
        else if ((a.replayRows || a.replaySourceX) && a.saveMode == kSaveNone)
            WaitWorkers(REPLAY_READY, 0, GetBlockNum());
        // Same scheduler/owner for recompute and dB; the dB sequence proves
        // the matching saved Gate/Up tile is already complete for save=none.
        if (a.saveMode == MegaMoeTrainW8A8::kSaveNone) RecomputeGateUp();
        dw1Expert_ = 0;
        priorityDw1_ = bool(a.balanceMap);
        SelectDw1Expert();
        dw1Job_ = GetBlockIdx();
        dw1GradReady_ = 0;
        dw1XReady_ = 0;
        if (!overlapRoutedDhp) ComputeDBTiles();
        ComputeEarlyDw2();
        ComputeWgrad();
        CubeWait();
    }
}
