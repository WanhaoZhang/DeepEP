// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once
#include <cstdint>

namespace deepep::megamoe {
// Opt-in policies have a separate kernel image. Other shapes, transports,
// save modes and activation contracts always use the baseline image.
inline bool UseW8A8Tuning(uint32_t world, uint32_t tokens, uint32_t hidden, uint32_t ffn,
                         uint32_t topk, uint32_t experts, uint32_t transport, float limit,
                         bool shared_mx, bool saved_mx, bool replay_x, bool bf16_dispatch,
                         bool fp32_topk)
{
    return world == 8 && tokens == 4096 && hidden == 7168 && ffn == 2560 && topk == 8 &&
           experts == 8 && transport == 22 && limit == 10.0F && shared_mx && saved_mx &&
           replay_x && !bf16_dispatch && !fp32_topk;
}
} // namespace deepep::megamoe
