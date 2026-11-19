#pragma once
#include "roi/reference.hpp"

namespace roi::bench {
inline constexpr const char *generator_version = "roi-workloads-v1";
struct WorkloadConfig {
    std::string geometry = "controlled"; // See geometries(). Nonperiodic only.
    std::uint64_t seed = 20261108;
    double occupancy = .20, delta = .001;
    bool localized = false;
    RoiConfig roi{};
};
struct Frame {
    std::uint64_t number = 0;
    Mask mask;
    std::vector<Counts> counts;
    std::size_t active = 0, activated = 0, deactivated = 0;
    double occupancy = 0, delta = 0;
    // Portable FNV-1a over explicit bytes of mask/counts; provenance checksum,
    // not cryptographic identity. Orchestrator supplies SHA256 of source/config.
    std::string checksum;
};
std::vector<std::string> geometries();
// Streaming O(grid) memory; next() reports deltas against the previous emitted
// frame. Controlled: round(p*N) active, 2*floor(delta*N/2) changed, balanced swaps.
// Rejects infeasible requested delta > 2*min(p,1-p), including rounded capacity.
class Workload {
  public:
    Workload(const Grid &, WorkloadConfig);
    Frame next();

  private:
    Grid grid_;
    WorkloadConfig config_;
    std::uint64_t rng_, frame_ = 0;
    Mask previous_;
    std::vector<BlockId> on_, off_;
    std::size_t swaps_ = 0;
    std::uint64_t random();
    std::size_t bounded(std::size_t);
    Mask geometry(std::uint64_t) const;
};
Frame describe_frame(Mask, std::vector<Counts>, const Mask &, std::uint64_t);
ParticleSnapshot particles(const Grid &, std::size_t count, std::uint64_t seed);
// Throws with a precise discrepancy. Counts/masks/labels/provenance exact;
// geometry tolerance 1e-18 m + 2e-11 * physical axis scale.
void require_same(const Grid &, const Index &, const Index &);
} // namespace roi::bench
