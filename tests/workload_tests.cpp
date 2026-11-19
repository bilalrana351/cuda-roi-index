#include "roi/workloads.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <set>
#include <stdexcept>
using namespace roi;
using namespace roi::bench;
namespace {
std::size_t checks = 0;
void check(bool v, int line) {
    ++checks;
    if (!v)
        throw std::runtime_error("workload check line " + std::to_string(line));
}
#define CHECK(...) check((__VA_ARGS__), __LINE__)
template <class F> void rejects(F f) {
    bool caught = false;
    try {
        f();
    } catch (const std::invalid_argument &) {
        caught = true;
    }
    CHECK(caught);
}
void controlled() {
    const Grid g({17, 13, 11}, {-3e-6, 1e-6, 2e-6}, {5e-6, 4e-6, 9e-6});
    for (bool local : {false, true})
        for (double p : {.01, .05, .1, .2, .8, .99})
            for (double delta : {0., .001, .01}) {
                if (delta > 2 * std::min(p, 1 - p))
                    continue;
                WorkloadConfig cfg{"controlled", 128901, p, delta, local, {}};
                Workload a(g, cfg), b(g, cfg);
                std::set<std::string> hashes;
                Mask old;
                for (unsigned k = 0; k < 100; ++k) {
                    auto f = a.next(), same = b.next();
                    CHECK(f.mask == same.mask);
                    CHECK(f.checksum == same.checksum);
                    CHECK(f.counts.size() == g.size());
                    CHECK(f.active ==
                          static_cast<std::size_t>(std::floor(p * static_cast<double>(g.size()) + .5)));
                    CHECK(classify(g, {}, f.counts) == f.mask);
                    CHECK(f.activated == f.deactivated);
                    CHECK(f.activated ==
                          (k ? static_cast<std::size_t>(std::floor(delta * static_cast<double>(g.size()) / 2))
                             : 0));
                    std::size_t changed = 0;
                    for (std::size_t i = 0; i < old.size(); ++i)
                        changed += old[i] != f.mask[i];
                    CHECK(changed == f.activated + f.deactivated);
                    old = f.mask;
                    hashes.insert(f.checksum);
                }
                CHECK(hashes.size() > 1); // statistics change even at delta=0.
            }
    for (double d : {.001, .01, .05, .1, .2}) {
        Workload w(g, {"controlled", 99, .2, d, false, {}});
        auto a = w.next(), b = w.next();
        CHECK(a.active == b.active);
        CHECK(b.activated + b.deactivated ==
              2 * static_cast<std::size_t>(std::floor(d * static_cast<double>(g.size()) / 2)));
    }
    for (auto rates : {std::pair<double, double>{0., 0.}, {1., 0.}, {.5, 1.}, {.8, .4}}) {
        Workload boundary(g, {"controlled", 4, rates.first, rates.second, false, {}});
        auto first = boundary.next(), second = boundary.next();
        CHECK(first.active == second.active);
        CHECK(second.activated == second.deactivated);
        CHECK(second.activated <= std::min(first.active, g.size() - first.active));
    }
    rejects([&] { Workload w(g, {"controlled", 0, .05, .2, false, {}}); });
    rejects([&] { Workload w(g, {"controlled", 0, 1.01, 0, false, {}}); });
    rejects([&] { Workload w(g, {"unknown", 0, .2, 0, false, {}}); });
    Workload a(g, {"controlled", 1, .2, .01, false, {}}), b(g, {"controlled", 2, .2, .01, false, {}});
    CHECK(a.next().mask != b.next().mask);
}
void topology() {
    Grid g({16, 16, 16}, {0, 0, 0}, {1e-6, 2e-6, 3e-6});
    Workload bridge(g, {"bridge", 8, .2, .001, false, {}});
    auto f0 = bridge.next(), f1 = bridge.next();
    auto a = rebuild_summaries(g, {}, f0.counts), b = rebuild_summaries(g, {}, f1.counts);
    CHECK(a.components.size() == 1);
    CHECK(b.components.size() == 2);
    CHECK(f1.deactivated == 1 && f1.activated == 0);
    CHECK(a.components[0].block_count > g.size() / 2);
    CHECK(b.components[0].block_count + b.components[1].block_count + 1 == a.components[0].block_count);
    Workload fragmented(g, {"fragmented", 0, .2, 0, false, {}});
    auto f = fragmented.next();
    auto index = rebuild_summaries(g, {}, f.counts);
    CHECK(index.components.size() == f.active);
    for (auto c : index.components)
        CHECK(c.block_count == 1);
    Workload filament(g, {"filament", 0, .2, 0, false, {}});
    f = filament.next();
    index = rebuild_summaries(g, {}, f.counts);
    CHECK(index.components.size() == 1);
    CHECK(f.active == 16 * 8 + 8);
    for (unsigned k = 1; k <= 10; ++k)
        f = filament.next();
    CHECK(f.deactivated == 1 && f.activated == 0);
    CHECK(rebuild_summaries(g, {}, f.counts).components.size() == 2);
    Workload merge(g, {"merge_split", 0, .2, 0, false, {}});
    std::set<std::size_t> sizes;
    for (unsigned k = 0; k < 40; ++k) {
        f = merge.next();
        sizes.insert(rebuild_summaries(g, {}, f.counts).components.size());
    }
    CHECK(sizes == std::set<std::size_t>({1, 2}));
    Workload birth(g, {"birth_death", 0, .2, 0, false, {}});
    bool empty = false, nonempty = false;
    for (unsigned k = 0; k < 100; ++k) {
        f = birth.next();
        empty |= f.active == 0;
        nonempty |= f.active > 0;
    }
    CHECK(empty && nonempty);
    for (auto kind : {"moving", "growth"}) {
        Workload w(g, {kind, 33, .2, .001, false, {}});
        std::set<std::size_t> occupancy;
        std::set<std::string> hashes;
        for (unsigned k = 0; k < 100; ++k) {
            f = w.next();
            occupancy.insert(f.active);
            hashes.insert(f.checksum);
            CHECK(classify(g, {}, f.counts) == f.mask);
        }
        CHECK(occupancy.size() > 5);
        CHECK(hashes.size() > 50);
    }
    Workload stats(g, {"stats_only", 0, .2, 0, false, {}});
    a = rebuild_summaries(g, {}, stats.next().counts);
    b = rebuild_summaries(g, {}, stats.next().counts);
    CHECK(a.labels == b.labels);
    CHECK(a.components[0].particles->high != b.components[0].particles->high);
}
void counts() {
    Grid g({8, 8, 8}, {-1e-6, 2e-6, 3e-6}, {2e-6, 4e-6, 7e-6});
    for (double alpha : {0., .1, .5, .8, 1.}) {
        RoiConfig cfg{0, alpha, 100};
        Workload w(g, {"controlled", 1, .2, .01, false, cfg});
        auto f = w.next();
        CHECK(classify(g, cfg, f.counts) == f.mask);
    }
    auto a = particles(g, 4096, 901), b = particles(g, 4096, 901);
    CHECK(a.selected_electron_species == b.selected_electron_species);
    CHECK(a.particles.size() == 4096);
    RoiConfig c{.5 * electron_mass_kg * speed_of_light_m_s * speed_of_light_m_s, .5, 1};
    auto sums = summarize(g, c, a);
    std::uint64_t total = 0, high = 0;
    for (auto s : sums) {
        total += s.total;
        high += s.high;
    }
    CHECK(total == 4096);
    CHECK(high > 1000 && high < 3000);
    for (std::size_t k = 0; k < a.particles.size(); ++k) {
        CHECK(a.particles[k].position_m == b.particles[k].position_m);
        CHECK(a.particles[k].momentum_kg_m_s == b.particles[k].momentum_kg_m_s);
        CHECK(g.locate(a.particles[k].position_m) < g.size());
    }
    auto idx = rebuild_particles(g, c, a);
    require_same(g, idx, idx);
    auto bad = idx;
    bad.labels[idx.components.front().label] = inactive;
    bool failed = false;
    try {
        require_same(g, idx, bad);
    } catch (const std::runtime_error &) {
        failed = true;
    }
    CHECK(failed);
}
} // namespace
int main() {
    try {
        controlled();
        topology();
        counts();
        std::cout << checks << " workload checks passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
