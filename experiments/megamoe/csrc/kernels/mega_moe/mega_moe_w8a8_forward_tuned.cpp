// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Isolate policy aliases and instantiated classes from the baseline image.
#define DEEPEP_MEGAMOE_W8A8_TUNED_ONLY 1
#define MegaMoeImpl MegaMoeTunedImpl
#define MegaMoeTrainW8A8 MegaMoeTunedTrainW8A8
#define mega_moe_w8a8_training_forward mega_moe_w8a8_training_forward_tuned
#define mega_moe_w8a8_training_forward_do mega_moe_w8a8_training_forward_tuned_do
#include "mega_moe.cpp"
