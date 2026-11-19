#include "roi/fixtures.hpp"
#include <stdexcept>
namespace roi {
namespace {
FixtureFrame frame(const Grid& g, std::string name,
                   std::vector<std::vector<BlockId>> groups) {
    Mask mask(g.size(), 0);
    for (const auto& group : groups) for (auto b : group) {
        if (b >= g.size() || mask[b]) throw std::logic_error("invalid fixture oracle");
        mask[b] = 1;
    }
    return {std::move(name), std::move(mask), std::move(groups)};
}
}
std::vector<FixtureSequence> topology_fixtures() {
    std::vector<FixtureSequence> result;
    const Grid line({7,1,1}, {-3,0,0}, {4,1,1});
    result.push_back({"bridge-chain-lifecycle", line, {
        frame(line,"empty",{}),
        frame(line,"appearance",{{0},{6}}),
        frame(line,"activation-chain-merge",{{0,1,2,3,4,5,6}}),
        frame(line,"bridge-removal-split",{{0,1,2},{4,5,6}}),
        frame(line,"extrema-removal-shrink",{{1,2},{4,5}}),
        frame(line,"simultaneous-move-and-merge",{{2,3,4}}),
        frame(line,"disappearance",{})}});
    const Grid square({3,3,1}, {0,0,0}, {3,3,1});
    result.push_back({"alternate-path", square, {
        frame(square,"ring",{{0,1,2,3,5,6,7,8}}),
        frame(square,"one-path-removed",{{0,2,3,5,6,7,8}}),
        frame(square,"both-paths-removed",{{0,3,6},{2,5,8}})}});
    const Grid cube({3,3,3}, {0,0,0}, {3,3,3});
    result.push_back({"contacts-and-boundaries", cube, {
        frame(cube,"singleton",{{13}}),
        frame(cube,"corner-only",{{0},{13},{26}}),
        frame(cube,"edge-only",{{0},{4}}),
        frame(cube,"no-row-or-plane-wrap",{{2},{3},{8},{9},{26}}),
        frame(cube,"three-axis-faces",{{0,1,3,9}}),
        frame(cube,"three-way-merge-before",{{0},{2},{4}}),
        frame(cube,"three-way-merge-after",{{0,1,2,4}})}});
    const Grid long_grid({64,2,1}, {0,0,0}, {64,2,1});
    std::vector<BlockId> filament;
    for (BlockId b = 0; b < 64; ++b) filament.push_back(b);
    std::vector<std::vector<BlockId>> fragments;
    for (BlockId b = 0; b < 64; b += 2) fragments.push_back({b});
    result.push_back({"long-and-fragmented",long_grid,{
        frame(long_grid,"long-filament",{filament}),
        frame(long_grid,"fragmented",fragments)}});
    const Grid full({2,2,2}, {-2,-4,-6}, {2,4,6});
    result.push_back({"full-volume",full,{frame(full,"full",{{0,1,2,3,4,5,6,7}})}});
    return result;
}
} // namespace roi
