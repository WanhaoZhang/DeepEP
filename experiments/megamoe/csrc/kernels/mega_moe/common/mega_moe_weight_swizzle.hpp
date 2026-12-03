// Adapted from DeepGEMM-Ascend fd5d22d, scheduler.hpp::swizzled_block.
// Copyright (c) 2026 DeepSeek
// MIT License; see third-party/DeepGEMM-Ascend.LICENSE.
#pragma once
#include <cstdint>
#ifdef MEGA_MOE_HOST_TEST
#define MEGA_MOE_SWIZZLE_INLINE inline
#else
#define MEGA_MOE_SWIZZLE_INLINE __aicore__ inline
#endif

namespace MegaMoeTrainW8A8 {
struct WeightTileCoord { uint32_t m, n; };

// Each task owns one full-K output tile. No atomics, split-K, or change to
// accumulation order. groupM is 4 or 8; tail groups retain row-major order.
MEGA_MOE_SWIZZLE_INLINE WeightTileCoord SwizzleWeightTile(uint32_t job, uint32_t ms, uint32_t ns,
                                                         uint32_t groupM, bool xorN, bool snake)
{
    if (ms < groupM) return {job / ns, job % ns};
    const uint32_t tailM = ms - ms % groupM, tail = tailM * ns;
    if (job >= tail) return {tailM + (job - tail) / ns, (job - tail) % ns};
    const uint32_t groupN = 32 / groupM, nGroups = ns / groupN;
    const uint32_t superrow = job / (groupM * ns), within = job % (groupM * ns);
    const uint32_t full = nGroups * 32;
    if (within < full) {
        const uint32_t group = within / 32, local = within % 32, m = local & (groupM - 1);
        uint32_t n = local / groupM;
        // Keep XOR inside the N subgroup, including GROUP_M=8 (GROUP_N=4).
        if (xorN) n ^= m & (groupN - 1);
        const uint32_t nGroup = snake && (superrow & 1) ? nGroups - 1 - group : group;
        return {superrow * groupM + m, nGroup * groupN + n};
    }
    const uint32_t rem = within - full;
    return {superrow * groupM + (rem & (groupM - 1)), nGroups * groupN + rem / groupM};
}
} // namespace MegaMoeTrainW8A8
#undef MEGA_MOE_SWIZZLE_INLINE
