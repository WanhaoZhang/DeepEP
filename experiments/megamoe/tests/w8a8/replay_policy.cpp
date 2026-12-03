// Execute the same scalar placement policy on recorded expert histograms.
#include <array>
#include <iostream>
#include <sstream>
#include <string>

#include "moonep_cost_placement.hpp"

int main()
{
    using namespace MegaMoeBalance;
    int home = 0, capacity = 0;
    RankPlacementCost cost{};
    std::string header;
    std::getline(std::cin, header);
    std::istringstream profile(header);
    if (!(profile >> home >> capacity >> cost.rowNs >> cost.ownerReplicaNs >> cost.workerReplicaNs >> cost.activeNs) ||
        home < 1 || home > int(kMaxHomeExperts)) return 2;
    profile >> cost.uncertaintyNs;
    std::string name;
    while (std::cin >> name) {
        std::array<int32_t, kCostMaxMoves> counts{};
        std::array<int32_t, kCostRanks> loads{};
        for (int e = 0; e < kCostRanks * home; ++e) {
            if (!(std::cin >> counts[e]) || counts[e] < 0) return 2;
            loads[e / home] += counts[e];
        }
        std::array<PlacementMove, kCostMaxMoves> moves{};
        const int take = ChoosePlacementMoves(counts.data(), home, capacity, cost, moves.data());
        int moved = 0;
        for (int i = 0; i < take; ++i) {
            const auto [expert, worker, rows] = moves[i];
            loads[expert / home] -= rows;
            loads[worker] += rows;
            moved += rows;
        }
        std::cout << name << ' ' << take << ' ' << moved;
        for (const int load : loads) std::cout << ' ' << load;
        std::cout << '\n';
    }
}
