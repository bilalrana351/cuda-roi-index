#include "roi/workloads.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace roi::bench {
namespace {
std::uint64_t splitmix(std::uint64_t &state) {
    auto z = (state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}
std::size_t draw(std::uint64_t &s, std::size_t n) {
    if (!n)
        throw std::invalid_argument("empty RNG range");
    const auto limit = (std::uint64_t{0} - static_cast<std::uint64_t>(n)) % n;
    for (;;) {
        auto x = splitmix(s);
        if (x >= limit)
            return static_cast<std::size_t>(x % n);
    }
}
std::string fingerprint(const Mask &m, const std::vector<Counts> &counts) {
    std::uint64_t h = UINT64_C(14695981039346656037);
    auto byte = [&](std::uint8_t b) {
        h ^= b;
        h *= UINT64_C(1099511628211);
    };
    for (auto b : m)
        byte(b);
    for (auto c : counts)
        for (auto v : {c.total, c.high})
            for (unsigned k = 0; k < 8; ++k)
                byte(static_cast<std::uint8_t>(v >> (8 * k)));
    std::ostringstream s;
    s << std::hex << std::setw(16) << std::setfill('0') << h;
    return s.str();
}
} // namespace
std::vector<std::string> geometries() {
    return {"controlled", "empty",       "full",        "compact", "fragmented", "filament",  "moving",
            "growth",     "birth_death", "merge_split", "bridge",  "stats_only", "hot_stats", "hole"};
}
std::uint64_t Workload::random() {
    return splitmix(rng_);
}
std::size_t Workload::bounded(std::size_t n) {
    return draw(rng_, n);
}
Workload::Workload(const Grid &g, WorkloadConfig c) : grid_(g), config_(std::move(c)), rng_(config_.seed) {
    config_.roi.validate();
    const auto names = geometries();
    if (std::find(names.begin(), names.end(), config_.geometry) == names.end())
        throw std::invalid_argument("unknown geometry");
    if (!std::isfinite(config_.occupancy) || config_.occupancy < 0 || config_.occupancy > 1 ||
        !std::isfinite(config_.delta) || config_.delta < 0 || config_.delta > 1)
        throw std::invalid_argument("invalid rates");
    if (config_.geometry == "controlled") {
        const auto feasible = 2 * std::min(config_.occupancy, 1 - config_.occupancy);
        if (config_.delta > feasible && config_.delta - feasible > 4 * std::numeric_limits<double>::epsilon())
            throw std::invalid_argument("infeasible constant-occupancy delta");
        const auto active =
            static_cast<std::size_t>(std::floor(config_.occupancy * static_cast<double>(g.size()) + .5));
        swaps_ = static_cast<std::size_t>(std::floor(config_.delta * static_cast<double>(g.size()) / 2));
        if (swaps_ > std::min(active, g.size() - active))
            throw std::invalid_argument("rounded delta exceeds mask capacity");
        std::vector<BlockId> ids(g.size());
        std::iota(ids.begin(), ids.end(), 0);
        for (std::size_t i = ids.size(); i > 1; --i)
            std::swap(ids[i - 1], ids[bounded(i)]);
        on_.assign(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(active));
        off_.assign(ids.begin() + static_cast<std::ptrdiff_t>(active), ids.end());
    }
    if (*std::min_element(g.shape().begin(), g.shape().end()) < 8 &&
        (config_.geometry == "bridge" || config_.geometry == "merge_split"))
        throw std::invalid_argument("bridge geometry requires >=8 cells on each axis");
}
Mask Workload::geometry(std::uint64_t t) const {
    Mask m(grid_.size(), 0);
    const auto n = grid_.shape();
    const auto phase = 2 * 3.14159265358979323846 * static_cast<double>(t % 100) / 100.;
    const double offset = static_cast<double>(config_.seed % 31) / 1000.;
    for (BlockId b = 0; b < m.size(); ++b) {
        auto q = grid_.coordinates(b);
        const double x = (static_cast<double>(q[0]) + .5) / static_cast<double>(n[0]);
        const double y = (static_cast<double>(q[1]) + .5) / static_cast<double>(n[1]);
        const double z = (static_cast<double>(q[2]) + .5) / static_cast<double>(n[2]);
        bool on = false;
        const auto &k = config_.geometry;
        if (k == "full")
            on = true;
        else if (k == "compact" || k == "stats_only" || k == "hot_stats")
            on = (x - .5) * (x - .5) + (y - .5) * (y - .5) + (z - .5) * (z - .5) < .12;
        else if (k == "fragmented")
            on = ((q[0] + q[1] + q[2]) % 2 == 0 && (b + config_.seed) % 5 < 2);
        else if (k == "filament") {
            // One-cell serpentine in a fixed interior z plane. Alternate rows
            // connect only at their ends, no diagonal or periodic edges.
            const auto row = q[1] / 2;
            on = q[2] == n[2] / 2 && (q[1] % 2 == 0 || q[0] == (row % 2 == 0 ? n[0] - 1 : 0));
            // Interior one-cell deletion splits the long path every 10 frames.
            // Construction frame zero remains the complete filament.
            if (t % 20 >= 10 && q[0] == n[0] / 2 && q[1] == 2 * (n[1] / 4) && q[2] == n[2] / 2)
                on = false;
        } else if (k == "moving") {
            const double cx = .5 + .16 * std::sin(phase + offset), cy = .5 + .12 * std::cos(phase + offset);
            const double rx = .20 + .035 * std::sin(phase * 2), ry = .22 - .03 * std::sin(phase * 2);
            on = std::pow((x - cx) / rx, 2) + std::pow((y - cy) / ry, 2) + std::pow((z - .5) / .24, 2) < 1;
        } else if (k == "growth") {
            const double r = .10 + .24 * (.5 - .5 * std::cos(phase));
            on = (x - .5) * (x - .5) + (y - .5) * (y - .5) + (z - .5) * (z - .5) < r * r;
        } else if (k == "birth_death") {
            on = t % 40 >= 10 && t % 40 < 30 && x > .25 && x < .45 && y > .3 && y < .6 && z > .3 && z < .6;
            on = on || (t % 60 >= 30 && x > .65 && x < .85 && y > .3 && y < .6 && z > .3 && z < .6);
        } else if (k == "bridge" || k == "merge_split") {
            const auto mid = n[0] / 2;
            on = (q[0] >= 1 && q[0] < n[0] - 1 && q[0] != mid && q[1] >= 1 && q[1] < n[1] - 1 && q[2] >= 1 &&
                  q[2] < n[2] - 1);
            const bool connected = k == "bridge" ? t % 4 == 0 : (t / 10) % 2 == 1;
            on = on || (connected && q[0] == mid && q[1] == n[1] / 2 && q[2] == n[2] / 2);
        } else if (k == "hole")
            on = x > .1 && x < .9 && y > .1 && y < .9 && z > .1 && z < .9 &&
                 !(x > .25 && x < .75 && y > .25 && y < .75 && z > .25 && z < .75);
        m[b] = static_cast<std::uint8_t>(on);
    }
    return m;
}
Frame describe_frame(Mask m, std::vector<Counts> counts, const Mask &prev, std::uint64_t t) {
    if (m.size() != counts.size() || (!prev.empty() && prev.size() != m.size()) || m.empty())
        throw std::invalid_argument("frame size mismatch");
    Frame f;
    f.number = t;
    for (std::size_t b = 0; b < m.size(); ++b) {
        if (m[b] > 1)
            throw std::invalid_argument("nonbinary frame");
        f.active += m[b];
        if (!prev.empty()) {
            f.activated += m[b] && !prev[b];
            f.deactivated += !m[b] && prev[b];
        }
    }
    f.occupancy = static_cast<double>(f.active) / static_cast<double>(m.size());
    f.delta = static_cast<double>(f.activated + f.deactivated) / static_cast<double>(m.size());
    f.checksum = fingerprint(m, counts);
    f.mask = std::move(m);
    f.counts = std::move(counts);
    return f;
}
Frame Workload::next() {
    Mask m;
    if (config_.geometry == "controlled") {
        if (frame_) {
            if (config_.localized && swaps_) {
                const auto center = grid_.coordinates(static_cast<BlockId>(random() % grid_.size()));
                auto distance = [&](BlockId b) {
                    auto q = grid_.coordinates(b);
                    std::size_t d = 0;
                    for (unsigned a = 0; a < 3; ++a) {
                        auto v = q[a] > center[a] ? q[a] - center[a] : center[a] - q[a];
                        d += v * v;
                    }
                    return d;
                };
                auto less = [&](BlockId a, BlockId b) {
                    auto da = distance(a), db = distance(b);
                    return da < db || (da == db && a < b);
                };
                if (swaps_ < on_.size())
                    std::nth_element(on_.begin(), on_.begin() + static_cast<std::ptrdiff_t>(swaps_),
                                     on_.end(), less);
                if (swaps_ < off_.size())
                    std::nth_element(off_.begin(), off_.begin() + static_cast<std::ptrdiff_t>(swaps_),
                                     off_.end(), less);
            } else
                for (std::size_t i = 0; i < swaps_; ++i) {
                    std::swap(on_[i], on_[i + bounded(on_.size() - i)]);
                    std::swap(off_[i], off_[i + bounded(off_.size() - i)]);
                }
            for (std::size_t i = 0; i < swaps_; ++i)
                std::swap(on_[i], off_[i]);
        }
        m.assign(grid_.size(), 0);
        for (auto b : on_)
            m[b] = 1;
    } else
        m = geometry(frame_);
    const auto total = std::max<std::uint64_t>(100, config_.roi.minimum_count);
    if (total > max_block_count)
        throw std::invalid_argument("synthetic Nmin beyond count capacity");
    std::vector<Counts> counts(m.size());
    for (BlockId b = 0; b < m.size(); ++b) {
        auto jitter = (frame_ + b % 7) % 7;
        if (config_.geometry == "hot_stats") {
            const auto q = grid_.coordinates(b);
            bool hot = true;
            for (unsigned axis = 0; axis < 3; ++axis)
                hot = hot && q[axis] / 8 == grid_.shape()[axis] / 16;
            jitter = hot ? frame_ % 7 : b % 7;
        }
        if (m[b]) {
            auto high = static_cast<std::uint64_t>(static_cast<double>(total) * .8);
            if (config_.roi.alpha > .8)
                high = total;
            else
                high = std::min(total, high + jitter);
            if (static_cast<double>(high) / static_cast<double>(total) < config_.roi.alpha)
                high = total;
            counts[b] = {total, high};
        } else if (config_.roi.alpha == 0)
            counts[b] = {0, 0};
        else {
            auto high =
                config_.roi.alpha > .2
                    ? std::min(total, static_cast<std::uint64_t>(static_cast<double>(total) * .1) + jitter)
                    : 0;
            counts[b] = {total, high};
        }
    }
    // Generation is outside all engine timing; protect the summary predicate.
    if (classify(grid_, config_.roi, counts) != m)
        throw std::runtime_error("generator summary predicate mismatch");
    auto f = describe_frame(std::move(m), std::move(counts), previous_, frame_++);
    previous_ = f.mask;
    return f;
}
ParticleSnapshot particles(const Grid &g, std::size_t count, std::uint64_t seed) {
    ParticleSnapshot s;
    s.selected_electron_species = {"synthetic_electrons"};
    s.particles.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto b = draw(seed, g.size());
        const auto p = g.center(b);
        // Seeded SI momentum safely away from chosen .5 m_e c^2 threshold.
        const double q = draw(seed, 2) ? 2. : .01;
        const double direction = draw(seed, 2) ? 1. : -1.;
        s.particles.push_back({p, {direction * q * electron_mass_kg * speed_of_light_m_s, 0, 0}, 1.});
    }
    return s;
}
void require_same(const Grid &g, const Index &a, const Index &b) {
    auto fail = [](const char *s) { throw std::runtime_error(s); };
    if (a.mask != b.mask)
        fail("mask mismatch");
    if (a.labels != b.labels)
        fail("canonical label mismatch");
    if (a.components.size() != b.components.size())
        fail("component count mismatch");
    const auto lo = g.lower(0), hi = g.upper(g.size() - 1);
    for (std::size_t i = 0; i < a.components.size(); ++i) {
        auto &x = a.components[i];
        auto &y = b.components[i];
        if (x.label != y.label || x.block_count != y.block_count ||
            x.snapshot_version != y.snapshot_version || x.status != y.status ||
            x.particles.has_value() != y.particles.has_value())
            fail("component metadata mismatch");
        if (x.particles &&
            (x.particles->total != y.particles->total || x.particles->high != y.particles->high))
            fail("component counts mismatch");
        for (unsigned k = 0; k < 3; ++k) {
            const auto tol = 1e-18 + 2e-11 * std::max({hi[k] - lo[k], std::abs(lo[k]), std::abs(hi[k])});
            for (auto pair : {std::pair<double, double>{x.lower_m[k], y.lower_m[k]},
                              {x.upper_m[k], y.upper_m[k]},
                              {x.centroid_m[k], y.centroid_m[k]}})
                if (!std::isfinite(pair.first) || !std::isfinite(pair.second) ||
                    std::abs(pair.first - pair.second) > tol)
                    fail("SI geometry mismatch");
        }
    }
}
} // namespace roi::bench
