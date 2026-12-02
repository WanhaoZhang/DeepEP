// Copyright (c) 2026, Lu Lu
#pragma once

namespace MegaMoeImpl {
// Partition one expert in its canonical peer order; small EP splits a peer across workers.
template <class Boundary, class Visit>
__aicore__ inline void VisitReplayPeerRanges(uint32_t world, uint32_t worker, uint32_t workers,
                                             const Boundary& boundary, const Visit& visit)
{
    const uint32_t parts = (workers + world - 1) / world;
    for (uint32_t task = worker; task < world * parts; task += workers) {
        const uint32_t source = task / parts;
        const uint32_t begin = boundary(source), end = boundary(source + 1);
        const uint32_t share = (end - begin + parts - 1) / parts;
        const uint32_t first = begin + task % parts * share;
        if (first < end) visit(source, first, first + share < end ? first + share : end);
    }
}
}  // namespace MegaMoeImpl
