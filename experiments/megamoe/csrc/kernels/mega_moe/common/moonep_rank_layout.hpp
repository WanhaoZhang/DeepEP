#pragma once
#include "mega_moe_balance_layout.hpp"
namespace MegaMoeBalance {
// EP8 histogram and its own arrival/counter lines. The pure-vector planner
// must not advance the epochs of the mixed-core weight/gradient kernels.
constexpr uint32_t kRankBlocks = 32;
// Per-lane device cycle stamps for opt-in Timer builds. Keep status as the final eight words.
#define DEEPEP_RANK_MARKS(X) \
    X(ENTRY) \
    X(HIST_BEGIN) \
    X(HIST_CORE) \
    X(HIST_JOIN) \
    X(HIST_PUBLISH) \
    X(PUBLISH_LOCAL) \
    X(PUBLISH_SIGNAL) \
    X(PUBLISH_PEER) \
    X(PUBLISH_JOIN) \
    X(GATHER_DMA) \
    X(INIT_TRANSFERS) \
    X(GATHER_JOIN) \
    X(OWNER_LOAD) \
    X(OWNER_JOIN) \
    X(DEST_QUOTA) \
    X(QUOTA_JOIN) \
    X(EXPERT_ALLOC) \
    X(ALLOC_JOIN) \
    X(REPLICA_MAP) \
    X(SOURCE_QUOTA) \
    X(SOURCE_PREFIX) \
    X(PREFIX_JOIN) \
    X(CURSOR_TOTAL) \
    X(TOTAL_JOIN) \
    X(CURSOR_PREFIX) \
    X(CURSOR_JOIN) \
    X(ROUTE_IDS) \
    X(RETIRE_LOCAL) \
    X(RETIRE_SIGNAL) \
    X(RETIRE_PEER) \
    X(RETIRE_JOIN)
enum RankMark {
#define DEEPEP_RANK_ENUM(name) name,
    DEEPEP_RANK_MARKS(DEEPEP_RANK_ENUM)
#undef DEEPEP_RANK_ENUM
    kRankMarkCount
};
constexpr int kRankTimerInts = 2 * kRankBlocks * kRankMarkCount;

constexpr uint32_t kRankCountOffset = 512 + kRankBlocks * 64;
constexpr uint32_t kAdmissionOffset = kRankCountOffset + kMaxWorld * kMaxHomeExperts * 4;
constexpr uint32_t kRankWindowBytes = kAdmissionOffset + 64;
struct RankWorkspace {
    int sources, prefix, balance, transfers, alloc, boundaries, slots, coreCounts, receiveCounts, status, size;
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
    __host_aicore__
#endif
    constexpr explicit RankWorkspace(int e)
        : sources(0), prefix(8*e), balance(prefix+e), transfers(balance+8),
          alloc(transfers+64), boundaries(alloc+8*e), slots(boundaries+8*e),
          coreCounts(slots+8*e), receiveCounts(coreCounts+56*(e+8)),
          status(receiveCounts+8), size(status+8) {}
};
} // namespace MegaMoeBalance
