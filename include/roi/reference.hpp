#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace roi {
using Vec3 = std::array<double, 3>;
using BlockId = std::size_t;
inline constexpr BlockId inactive = std::numeric_limits<BlockId>::max();
// Per-block counts must be exactly representable when converted to binary64.
inline constexpr std::uint64_t max_block_count = std::uint64_t{1} << 53;
inline constexpr double electron_mass_kg = 9.1093837139e-31;
inline constexpr double speed_of_light_m_s = 299792458.0;

// Fixed physical lattice, x-fastest IDs; nonperiodic and half-open on every axis.
class Grid {
public:
    Grid(std::array<std::size_t, 3> shape, Vec3 lower_m, Vec3 upper_m);
    std::size_t size() const { return size_; }
    const auto& shape() const { return shape_; }
    BlockId id(std::array<std::size_t, 3> xyz) const;
    std::array<std::size_t, 3> coordinates(BlockId id) const;
    BlockId locate(Vec3 position_m) const; // Throws for outside/upper boundary.
    Vec3 lower(BlockId id) const;
    Vec3 upper(BlockId id) const;
    Vec3 center(BlockId id) const;
private:
    double edge(std::size_t axis, std::size_t i) const;
    std::array<std::size_t, 3> shape_;
    Vec3 lower_, upper_;
    std::size_t size_ = 1;
};
struct RoiConfig {
    double energy_threshold_J = 0.0;
    double alpha = 0.5; // Compared to binary64(high) / binary64(total).
    std::uint64_t minimum_count = 1;
    void validate() const;
};
struct Particle {
    Vec3 position_m;
    Vec3 momentum_kg_m_s; // Physical electron momentum, NOT normalized p/(m c).
    std::optional<double> weight; // Retained provenance; never used for counts.
};
struct ParticleSnapshot {
    // Caller attests ALL records are from precisely these selected electron species.
    std::vector<std::string> selected_electron_species;
    std::vector<Particle> particles;
};
struct Counts {
    std::uint64_t total = 0;
    std::uint64_t high = 0;
};
using Mask = std::vector<std::uint8_t>;
double kinetic_energy_J(Vec3 physical_momentum);
std::vector<Counts> summarize(const Grid&, const RoiConfig&, const ParticleSnapshot&);
Mask classify(const Grid&, const RoiConfig&, const std::vector<Counts>&);
struct Component {
    BlockId label; // Canonical minimum member ID, frame-local; NOT a tracking ID.
    std::size_t block_count = 0;
    Vec3 lower_m, upper_m, centroid_m;
    std::optional<Counts> particles; // Absent for mask-only input, including empty masks.
    enum class Status { rebuilt } status = Status::rebuilt;
    std::uint64_t snapshot_version = 0; // Caller-supplied provenance, no lineage meaning.
};
struct Index {
    Mask mask;
    std::vector<BlockId> labels;
    std::vector<Component> components; // Ascending canonical label order.
};
// Always rebuilds. Optional statistics must match the grid, but need not explain
// a supplied mask: that entrypoint isolates topology from ROI classification.
Index rebuild_mask(const Grid&, const Mask&, std::uint64_t snapshot_version = 0,
                   const std::optional<std::vector<Counts>>& statistics = std::nullopt);
Index rebuild_summaries(const Grid&, const RoiConfig&, const std::vector<Counts>&,
                        std::uint64_t snapshot_version = 0);
Index rebuild_particles(const Grid&, const RoiConfig&, const ParticleSnapshot&,
                        std::uint64_t snapshot_version = 0);
} // namespace roi
