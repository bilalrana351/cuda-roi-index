#include "roi/reference.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace roi {
namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}
void validate_counts(const Grid& g, const std::vector<Counts>& s) {
    require(s.size() == g.size(), "summary length must match grid");
    for (auto c : s) {
        require(c.high <= c.total, "high count exceeds total");
        require(c.total <= max_block_count, "per-block count exceeds binary64 exact-integer range");
    }
}
void add(std::uint64_t& target, std::uint64_t value) {
    if (value > std::numeric_limits<std::uint64_t>::max() - target)
        throw std::overflow_error("particle count overflow");
    target += value;
}
}
Grid::Grid(std::array<std::size_t, 3> shape, Vec3 lower, Vec3 upper)
    : shape_(shape), lower_(lower), upper_(upper) {
    for (std::size_t a = 0; a < 3; ++a) {
        require(shape[a] > 0, "grid dimensions must be positive");
        require(shape[a] <= (inactive - 1) / size_, "grid size overflow/reserved ID");
        size_ *= shape[a];
        require(std::isfinite(lower[a]) && std::isfinite(upper[a]) && upper[a] > lower[a],
                "grid bounds must be finite and increasing");
        require(std::isfinite(upper[a] - lower[a]), "grid extent overflow");
        // Conservative precision limit: ensure even the largest-magnitude edges
        // can resolve a block width. Reject numerically collapsed lattices.
        const double width = (upper[a] - lower[a]) / static_cast<double>(shape[a]);
        const double magnitude = std::max(std::abs(lower[a]), std::abs(upper[a]));
        require(width > 0 && width >= 4 * std::numeric_limits<double>::epsilon() * magnitude,
                "grid spacing too small for binary64 coordinates");
    }
}
double Grid::edge(std::size_t a, std::size_t i) const {
    if (i == shape_[a]) return upper_[a];
    return lower_[a] + (upper_[a] - lower_[a]) *
           (static_cast<double>(i) / static_cast<double>(shape_[a]));
}
BlockId Grid::id(std::array<std::size_t, 3> p) const {
    for (std::size_t a = 0; a < 3; ++a) require(p[a] < shape_[a], "block coordinate out of bounds");
    return p[0] + shape_[0] * (p[1] + shape_[1] * p[2]);
}
std::array<std::size_t, 3> Grid::coordinates(BlockId b) const {
    require(b < size_, "block ID out of bounds");
    return {b % shape_[0], (b / shape_[0]) % shape_[1], b / (shape_[0] * shape_[1])};
}
BlockId Grid::locate(Vec3 p) const {
    std::array<std::size_t, 3> xyz{};
    for (std::size_t a = 0; a < 3; ++a) {
        require(std::isfinite(p[a]) && p[a] >= lower_[a] && p[a] < upper_[a],
                "particle outside half-open domain or nonfinite");
        // Binary search the same rounded edges used by metadata. This avoids
        // floor-rounding disagreement exactly at or next to internal boundaries.
        std::size_t lo = 0, hi = shape_[a];
        while (hi - lo > 1) {
            const auto mid = lo + (hi - lo) / 2;
            if (p[a] < edge(a, mid)) hi = mid; else lo = mid;
        }
        xyz[a] = lo;
    }
    return id(xyz);
}
Vec3 Grid::lower(BlockId b) const {
    const auto p = coordinates(b);
    return {edge(0, p[0]), edge(1, p[1]), edge(2, p[2])};
}
Vec3 Grid::upper(BlockId b) const {
    const auto p = coordinates(b);
    return {edge(0, p[0]+1), edge(1, p[1]+1), edge(2, p[2]+1)};
}
Vec3 Grid::center(BlockId b) const {
    auto l = lower(b); const auto u = upper(b);
    for (std::size_t a = 0; a < 3; ++a) l[a] += (u[a] - l[a]) * 0.5;
    return l;
}
void RoiConfig::validate() const {
    require(std::isfinite(energy_threshold_J) && energy_threshold_J >= 0,
            "E0 must be finite nonnegative joules");
    require(std::isfinite(alpha) && alpha >= 0 && alpha <= 1, "alpha must be in [0,1]");
    require(minimum_count >= 1 && minimum_count <= max_block_count,
            "Nmin must be in [1, 2^53]");
}
double kinetic_energy_J(Vec3 p) {
    for (double v : p) require(std::isfinite(v), "nonfinite momentum");
    const double mc = electron_mass_kg * speed_of_light_m_s;
    const double q = std::hypot(p[0], p[1], p[2]) / mc;
    // Rationalized sqrt(1+q*q)-1 avoids cancellation at small momentum.
    const double energy = (q * (electron_mass_kg * speed_of_light_m_s * speed_of_light_m_s)) *
                          (q / (std::hypot(1.0, q) + 1.0));
    require(std::isfinite(energy), "momentum/energy outside supported binary64 range");
    return energy;
}
std::vector<Counts> summarize(const Grid& g, const RoiConfig& c, const ParticleSnapshot& s) {
    c.validate();
    require(!s.selected_electron_species.empty(), "electron species selection must be explicit");
    std::unordered_set<std::string> names;
    for (const auto& n : s.selected_electron_species)
        require(!n.empty() && names.insert(n).second, "empty/duplicate selected species");
    std::vector<Counts> result(g.size());
    for (const auto& p : s.particles) {
        if (p.weight) require(std::isfinite(*p.weight) && *p.weight >= 0, "invalid particle weight");
        const auto b = g.locate(p.position_m);
        const double energy = kinetic_energy_J(p.momentum_kg_m_s);
        add(result[b].total, 1);
        if (energy > c.energy_threshold_J) add(result[b].high, 1);
        require(result[b].total <= max_block_count, "per-block count exceeds supported range");
    }
    return result;
}
Mask classify(const Grid& g, const RoiConfig& c, const std::vector<Counts>& s) {
    c.validate(); validate_counts(g, s);
    Mask mask(g.size(), 0);
    for (BlockId b = 0; b < g.size(); ++b)
        mask[b] = s[b].total != 0 && s[b].total >= c.minimum_count &&
                  static_cast<double>(s[b].high) / static_cast<double>(s[b].total) >= c.alpha;
    return mask;
}
Index rebuild_mask(const Grid& g, const Mask& mask, std::uint64_t version,
                   const std::optional<std::vector<Counts>>& stats) {
    require(mask.size() == g.size(), "mask length must match grid");
    for (auto v : mask) require(v <= 1, "mask must be binary");
    if (stats) validate_counts(g, *stats);
    Index out{mask, std::vector<BlockId>(g.size(), inactive), {}};
    std::vector<BlockId> queue;
    for (BlockId seed = 0; seed < g.size(); ++seed) {
        if (!mask[seed] || out.labels[seed] != inactive) continue;
        Component comp{seed, 0, g.lower(seed), g.upper(seed), {0,0,0}, std::nullopt,
                       Component::Status::rebuilt, version};
        if (stats) comp.particles = Counts{};
        queue.clear(); queue.push_back(seed); out.labels[seed] = seed;
        for (std::size_t head = 0; head < queue.size(); ++head) {
            const auto b = queue[head]; const auto xyz = g.coordinates(b);
            const auto lower = g.lower(b), upper = g.upper(b), center = g.center(b);
            ++comp.block_count;
            for (std::size_t a = 0; a < 3; ++a) {
                comp.lower_m[a] = std::min(comp.lower_m[a], lower[a]);
                comp.upper_m[a] = std::max(comp.upper_m[a], upper[a]);
                // Deterministic online mean avoids overflowing sums of coordinates.
                comp.centroid_m[a] += (center[a] - comp.centroid_m[a]) /
                                         static_cast<double>(comp.block_count);
                for (int direction : {-1, 1}) {
                    auto n = xyz;
                    if (direction < 0) { if (n[a] == 0) continue; --n[a]; }
                    else { if (n[a] == g.shape()[a]-1) continue; ++n[a]; }
                    const auto neighbor = g.id(n);
                    if (mask[neighbor] && out.labels[neighbor] == inactive) {
                        out.labels[neighbor] = seed; queue.push_back(neighbor);
                    }
                }
            }
            if (stats) {
                add(comp.particles->total, (*stats)[b].total);
                add(comp.particles->high, (*stats)[b].high);
            }
        }
        out.components.push_back(comp);
    }
    return out;
}
Index rebuild_summaries(const Grid& g, const RoiConfig& c, const std::vector<Counts>& s,
                        std::uint64_t version) {
    return rebuild_mask(g, classify(g,c,s), version, s);
}
Index rebuild_particles(const Grid& g, const RoiConfig& c, const ParticleSnapshot& s,
                        std::uint64_t version) {
    return rebuild_summaries(g,c,summarize(g,c,s),version);
}
} // namespace roi
