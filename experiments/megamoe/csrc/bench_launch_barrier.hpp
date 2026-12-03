#pragma once

#include <atomic>
#include "shmem.h"

namespace deepep::megamoe::bench {
// Autograd can issue backward on a worker thread in the same rank process.
inline std::atomic_bool enabled{false};

inline void AlignLaunch(aclrtStream stream)
{
    if (enabled.load(std::memory_order_relaxed)) aclshmemx_barrier_all_on_stream(stream);
}
}  // namespace deepep::megamoe::bench
