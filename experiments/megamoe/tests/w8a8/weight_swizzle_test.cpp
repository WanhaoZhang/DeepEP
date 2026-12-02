#define MEGA_MOE_HOST_TEST
#include "common/mega_moe_weight_swizzle.hpp"
#include <cassert>
#include <vector>
#include <iostream>

int main()
{
    uint64_t cases = 0;
    for (uint32_t ms = 1; ms <= 65; ++ms)
        for (uint32_t ns = 1; ns <= 65; ++ns)
            for (uint32_t group : {4U, 8U})
                for (bool x : {false, true})
                    for (bool snake : {false, true}) {
                        std::vector<int> seen(ms * ns, 0);
                        for (uint32_t core = 0; core < 32; ++core)
                            for (uint32_t job = core; job < ms * ns; job += 32) {
                                auto c = MegaMoeTrainW8A8::SwizzleWeightTile(job, ms, ns, group, x, snake);
                                assert(c.m < ms && c.n < ns);
                                ++seen[c.m * ns + c.n];
                            }
                        for (int visits : seen) assert(visits == 1);
                        ++cases;
                    }
    std::cout << "PASS " << cases << " complete tile-ownership grids\n";
}
