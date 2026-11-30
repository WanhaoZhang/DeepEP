#pragma once

#include "kernel_operator.h"
#include "shmem.h"

namespace MegaMoeUrma {

// One AIV owns this QP. Its source rows can be reused as soon as this call returns.
__aicore__ inline void PutSpan(__gm__ uint8_t* symmetricDst, __gm__ uint8_t* src, uint32_t bytes, int peer, uint32_t qp)
{
    aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_S>(symmetricDst, src, nullptr, bytes, peer, qp);
    aclshmemx_udma_qp_quiet(peer, qp);
}

template <class DestinationRow>
__aicore__ inline void PutIndexedRows(__gm__ uint8_t* symmetricDst, __gm__ uint8_t* src, uint32_t rows,
                                      uint32_t rowBytes, int peer, uint32_t qp, __ubuf__ uint8_t* scratch,
                                      uint32_t eventId, DestinationRow destinationRow)
{
    constexpr uint32_t batchRows = 8;
    for (uint32_t first = 0; first < rows; first += batchRows) {
        const uint32_t count = rows - first < batchRows ? rows - first : batchRows;
        aclshmemx_submit_state_t state{};
        for (uint32_t i = first; i < first + count; ++i) {
            auto* dst = symmetricDst + destinationRow(i) * rowBytes;
            auto* source = src + uint64_t(i) * rowBytes;
            if (i + 1 == first + count)
                aclshmemx_udma_qp_put_nbi<uint8_t>(dst, source, scratch, rowBytes, peer, qp, eventId,
                                                   aclshmemx_submit_t(state));
            else
                aclshmemx_udma_qp_put_nbi<uint8_t>(dst, source, scratch, rowBytes, peer, qp, eventId,
                                                   aclshmemx_defer_t(state));
        }
    }
    aclshmemx_udma_qp_quiet(peer, qp);
}

}  // namespace MegaMoeUrma
