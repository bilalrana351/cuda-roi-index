#pragma once
#include "roi/reference.hpp"
namespace roi {
struct FixtureFrame {
    std::string name;
    Mask mask;
    // Explicit oracle groups; never derived from the reference CCL implementation.
    std::vector<std::vector<BlockId>> expected_partition;
};
struct FixtureSequence {
    std::string name;
    Grid grid;
    std::vector<FixtureFrame> frames;
};
std::vector<FixtureSequence> topology_fixtures();
} // namespace roi
