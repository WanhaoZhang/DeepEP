// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Experimental, default-off pipeline policies. The data/SF staging separation
// follows DeepGEMM-Ascend fd5d22d's fp8_gemm.hpp design; arithmetic is unchanged.
#pragma once
#ifndef DEEPEP_MEGAMOE_W8A8_INDEPENDENT_SCALE
#define DEEPEP_MEGAMOE_W8A8_INDEPENDENT_SCALE 0
#endif
#ifndef DEEPEP_MEGAMOE_W8A8_DATA_STAGES
#define DEEPEP_MEGAMOE_W8A8_DATA_STAGES 2
#endif
#ifndef DEEPEP_MEGAMOE_W8A8_SCALE_K_BLOCKS
#define DEEPEP_MEGAMOE_W8A8_SCALE_K_BLOCKS 2
#endif
#ifndef DEEPEP_MEGAMOE_W8A8_WEIGHT_ORDER
#define DEEPEP_MEGAMOE_W8A8_WEIGHT_ORDER 0
#endif
#ifndef DEEPEP_MEGAMOE_W8A8_PERSISTENT_WGRAD
#define DEEPEP_MEGAMOE_W8A8_PERSISTENT_WGRAD 0
#endif

#ifndef DEEPEP_MEGAMOE_W8A8_WEIGHT_PREFETCH
#define DEEPEP_MEGAMOE_W8A8_WEIGHT_PREFETCH 0
#endif

namespace MegaMoeTrainW8A8 {
struct TunedMxPolicy : Catlass::Gemm::MmadMx<Catlass::Arch::Ascend950, true,
    DEEPEP_MEGAMOE_W8A8_SCALE_K_BLOCKS, 1, false,
    DEEPEP_MEGAMOE_W8A8_DATA_STAGES, DEEPEP_MEGAMOE_W8A8_DATA_STAGES, 2, 2> {};
}
