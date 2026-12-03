// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once
#include <cstdint>

namespace deepep::megamoe {
// Opt-in policies have a separate kernel image. Other shapes, transports,
// save modes and activation contracts always use the baseline image.
inline bool UseW8A8Tuning(uint32_t world, uint32_t tokens, uint32_t hidden, uint32_t ffn,
                         uint32_t topk, uint32_t experts, uint32_t transport, float limit,
                         bool shared_mx, bool saved_mx, bool replay_x, bool bf16_dispatch,
                         bool fp32_topk, bool flexbal = false)
{
    // Only the B7 scale/data pipeline is selected for physical expert slots.
#if DEEPEP_MEGAMOE_W8A8_INDEPENDENT_SCALE && DEEPEP_MEGAMOE_W8A8_DATA_STAGES == 3 && \
    DEEPEP_MEGAMOE_W8A8_SCALE_K_BLOCKS == 16 && DEEPEP_MEGAMOE_W8A8_WEIGHT_PREFETCH && \
    !DEEPEP_MEGAMOE_W8A8_WEIGHT_ORDER && !DEEPEP_MEGAMOE_W8A8_FORWARD_ORDER && \
    !DEEPEP_MEGAMOE_W8A8_PIPELINED_UNPERMUTE && !DEEPEP_MEGAMOE_W8A8_PERSISTENT_WGRAD
    constexpr bool physicalPolicy = true;
#else
    constexpr bool physicalPolicy = false;
#endif
    return world == 8 && tokens == 4096 && hidden == 7168 && ffn == 2560 && topk == 8 &&
           ((!flexbal && experts == 8 && transport == 22) ||
            (flexbal && physicalPolicy && experts == 16 && (transport == 0 || transport == 2))) && limit == 10.0F && shared_mx && saved_mx &&
           replay_x && !bf16_dispatch && !fp32_topk;
}
} // namespace deepep::megamoe
