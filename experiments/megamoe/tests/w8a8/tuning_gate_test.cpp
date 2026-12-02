// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#include <cassert>
#include <iostream>
#include "w8a8_tuning_gate.hpp"

int main()
{
    using deepep::megamoe::UseW8A8Tuning;
    assert(UseW8A8Tuning(8, 4096, 7168, 2560, 8, 8, 22, 10, true, true, true, false, false));
    const unsigned baseline[] = {8, 4096, 7168, 2560, 8, 8, 22};
    for (unsigned field = 0; field < 7; ++field) {
        unsigned values[7];
        for (unsigned i = 0; i < 7; ++i) values[i] = baseline[i];
        ++values[field];
        assert(!UseW8A8Tuning(values[0], values[1], values[2], values[3], values[4], values[5],
                              values[6], 10, true, true, true, false, false));
    }
    assert(!UseW8A8Tuning(8, 4096, 7168, 2560, 8, 8, 22, 0, true, true, true, false, false));
    for (unsigned field = 0; field < 5; ++field) {
        bool values[] = {true, true, true, false, false};
        values[field] = !values[field];
        assert(!UseW8A8Tuning(8, 4096, 7168, 2560, 8, 8, 22, 10,
                              values[0], values[1], values[2], values[3], values[4]));
    }
    std::cout << "PASS exact tuning gate and all individual exclusions\n";
}
