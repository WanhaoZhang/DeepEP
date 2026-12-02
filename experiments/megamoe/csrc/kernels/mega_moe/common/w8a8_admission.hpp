// Copyright (c) 2026, FlexBal contributors
#pragma once
#include "kernel_operator.h"
#include "mega_moe_balance_layout.hpp"

namespace MegaMoeBalance {
using namespace AscendC;

// The planner broadcasts all eight decisions before releasing the consumer stream.
__aicore__ inline bool Admitted(uint64_t address)
{
    if (!address) return true;
    auto* status = reinterpret_cast<__gm__ int32_t*>(address);
    for (uint32_t rank = 0; rank < kMaxWorld; ++rank)
        if (ReadGmByPassDCache(status + rank) < 0) return false;
    return true;
}

}  // namespace MegaMoeBalance
