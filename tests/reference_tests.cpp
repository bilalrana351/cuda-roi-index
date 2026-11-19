#include "roi/fixtures.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
int checks = 0;
void check(bool value, const char* expression, int line) {
    ++checks;
    if (!value) throw std::runtime_error(std::string("line ") + std::to_string(line) + ": " + expression);
}
#define CHECK(...) check((__VA_ARGS__), #__VA_ARGS__, __LINE__)
void close(double a, double b) {
    CHECK(std::isfinite(a));
    CHECK(std::abs(a-b) <= 1e-12 * std::max({1.0, std::abs(a), std::abs(b)}));
}
template<class F> void invalid(F f) {
    bool caught = false;
    try { f(); } catch (const std::invalid_argument&) { caught = true; }
    CHECK(caught);
}
using Groups = std::vector<std::vector<roi::BlockId>>;
Groups partition(const roi::Index& index) {
    Groups groups;
    for (const auto& c : index.components) {
        std::vector<roi::BlockId> members;
        for (roi::BlockId b = 0; b < index.labels.size(); ++b)
            if (index.labels[b] == c.label) members.push_back(b);
        CHECK(!members.empty()); CHECK(c.label == members.front());
        CHECK(c.block_count == members.size());
        groups.push_back(members);
    }
    return groups;
}
Groups sorted(Groups g) {
    for (auto& v : g) std::sort(v.begin(), v.end());
    std::sort(g.begin(),g.end()); return g;
}
void fixtures() {
    std::size_t frames = 0;
    for (const auto& sequence : roi::topology_fixtures()) {
        std::uint64_t version = 10;
        for (const auto& frame : sequence.frames) {
            const auto index = roi::rebuild_mask(sequence.grid,frame.mask,version);
            CHECK(partition(index) == sorted(frame.expected_partition));
            CHECK(index.mask == frame.mask);
            CHECK(roi::rebuild_mask(sequence.grid,frame.mask,version).labels == index.labels);
            for (roi::BlockId b = 0; b < index.mask.size(); ++b)
                CHECK((index.labels[b] != roi::inactive) == (index.mask[b] == 1));
            for (const auto& c : index.components) {
                CHECK(!c.particles); CHECK(c.snapshot_version == version);
                CHECK(c.status == roi::Component::Status::rebuilt);
            }
            ++version; ++frames;
        }
    }
    CHECK(frames == 20);
    // Explicit physical metadata, including unequal cell dimensions and shrink.
    const roi::Grid g({4,2,1},{-4,-2,10},{4,6,12});
    const auto a = roi::rebuild_mask(g,{1,1,1,0,0,0,1,0});
    CHECK(partition(a) == Groups{{0,1,2,6}});
    const auto& c = a.components.at(0);
    CHECK(c.lower_m == roi::Vec3{-4,-2,10}); CHECK(c.upper_m == roi::Vec3{2,6,12});
    CHECK(c.centroid_m == roi::Vec3{-0.5,1,11});
    const auto b = roi::rebuild_mask(g,{0,1,1,0,0,0,0,0});
    CHECK(b.components.at(0).lower_m == roi::Vec3{-2,-2,10});
    CHECK(b.components.at(0).upper_m == roi::Vec3{2,2,12});
    CHECK(b.components.at(0).centroid_m == roi::Vec3{0,0,11});
}
void thresholds_and_statistics() {
    const roi::Grid g({6,1,1},{0,0,0},{6,1,1});
    const std::vector<roi::Counts> counts{{0,0},{3,2},{4,1},{4,2},{4,3},{6,3}};
    const roi::RoiConfig c{0,0.5,4};
    CHECK(roi::classify(g,c,counts) == roi::Mask({0,0,0,1,1,1}));
    CHECK(roi::classify(g,{0,std::nextafter(0.5,1.0),4},counts) == roi::Mask({0,0,0,0,1,0}));
    CHECK(roi::classify(g,{0,std::nextafter(0.5,0.0),4},counts) == roi::Mask({0,0,0,1,1,1}));
    CHECK(roi::classify(g,{0,0,1},counts) == roi::Mask({0,1,1,1,1,1}));
    CHECK(roi::classify(g,{0,1,1},counts) == roi::Mask({0,0,0,0,0,0}));
    auto all_high = counts; all_high[1] = {3,3};
    CHECK(roi::classify(g,{0,1,1},all_high) == roi::Mask({0,1,0,0,0,0}));
    auto changed = counts; changed[3] = {8,5}; changed[4] = {10,8};
    const auto before = roi::rebuild_summaries(g,c,counts,1);
    const auto after = roi::rebuild_summaries(g,c,changed,2);
    CHECK(before.mask == after.mask); CHECK(before.labels == after.labels);
    CHECK(before.components.at(0).particles->total == 14);
    CHECK(before.components.at(0).particles->high == 8);
    CHECK(after.components.at(0).particles->total == 24);
    CHECK(after.components.at(0).particles->high == 16);
    CHECK(after.components.at(0).centroid_m == before.components.at(0).centroid_m);
    CHECK(after.components.at(0).snapshot_version == 2);
    CHECK(!roi::rebuild_mask(g,before.mask).components.at(0).particles);
    CHECK(roi::rebuild_mask(g,before.mask,0,counts).components.at(0).particles->total == 14);
}
void particles() {
    const roi::Grid g({2,1,1},{-1,0,0},{1,1,1});
    const double mc = roi::electron_mass_kg * roi::speed_of_light_m_s;
    CHECK(roi::kinetic_energy_J({0,0,0}) == 0);
    const double energy = roi::kinetic_energy_J({mc,0,0});
    const double expected = (std::sqrt(2.0)-1) * roi::electron_mass_kg *
                            roi::speed_of_light_m_s * roi::speed_of_light_m_s;
    CHECK(std::abs(energy/expected - 1) < 1e-14);
    CHECK(roi::kinetic_energy_J({-mc,0,0}) == energy);
    CHECK(roi::kinetic_energy_J({0,mc,0}) == energy);
    // Nonrelativistic limit must not collapse through sqrt cancellation.
    const double small = roi::kinetic_energy_J({mc*1e-10,0,0});
    CHECK(small > 0); CHECK(std::abs(small/(0.5*roi::electron_mass_kg*
        roi::speed_of_light_m_s*roi::speed_of_light_m_s*1e-20)-1) < 1e-14);
    CHECK(std::isfinite(roi::kinetic_energy_J({mc*1e100,0,0})));
    roi::ParticleSnapshot s{{"plasma_electrons","beam_electrons"}, {
        {{-1,0,0},{mc,0,0},1000}, {{-0.5,0.5,0.5},{0,0,0},0},
        {{0,0.5,0.5},{mc,0,0},std::nullopt}}};
    auto equal = roi::summarize(g,{energy,0.5,1},s);
    CHECK(equal[0].total == 2 && equal[0].high == 0);
    CHECK(equal[1].total == 1 && equal[1].high == 0);
    auto below = roi::summarize(g,{std::nextafter(energy,0.0),0.5,1},s);
    CHECK(below[0].high == 1 && below[1].high == 1);
    auto above = roi::summarize(g,{std::nextafter(energy,INFINITY),0.5,1},s);
    CHECK(above[0].high == 0 && above[1].high == 0);
    CHECK(roi::rebuild_particles(g,{0,0.5,2},s).mask == roi::Mask({1,0}));
    s.particles[0].weight = 1e-100;
    CHECK(roi::rebuild_particles(g,{0,0.5,2},s).mask == roi::Mask({1,0}));
    CHECK(roi::rebuild_particles(g,{},{{"electrons"},{}}).components.empty());
}
void grid_boundaries() {
    const roi::Grid g({3,2,2},{-1,-2,-3},{2,2,3});
    CHECK(g.id({2,1,1}) == 11);
    CHECK(g.coordinates(11) == std::array<std::size_t,3>{2,1,1});
    CHECK(g.locate({-1,-2,-3}) == 0);
    CHECK(g.locate({0,0,0}) == 10);
    CHECK(g.locate({std::nextafter(0.0,-1.0),0,0}) == 9);
    CHECK(g.locate({std::nextafter(2.0,0.0),std::nextafter(2.0,0.0),std::nextafter(3.0,0.0)}) == 11);
    for (int a = 0; a < 3; ++a) {
        roi::Vec3 p{0,0,0}; p[static_cast<std::size_t>(a)] = a == 2 ? 3 : 2;
        invalid([&]{g.locate(p);});
    }
    const roi::Grid fractional({7,1,1},{-0.3,0,0},{0.8,1,1});
    for (std::size_t b = 1; b < 7; ++b) {
        const auto p = fractional.lower(b);
        CHECK(fractional.locate(p) == b);
        auto below = p; below[0] = std::nextafter(p[0],-INFINITY);
        CHECK(fractional.locate(below) == b-1);
    }
}
void validation() {
    using roi::Grid;
    invalid([]{Grid({0,1,1},{0,0,0},{1,1,1});});
    invalid([]{Grid({roi::inactive,2,1},{0,0,0},{1,1,1});});
    invalid([]{Grid({1,1,1},{0,0,0},{0,1,1});});
    invalid([]{Grid({1,1,1},{0,0,0},{INFINITY,1,1});});
    invalid([]{Grid({1,1,1},{NAN,0,0},{1,1,1});});
    invalid([]{Grid({1,1,1},{-1e308,0,0},{1e308,1,1});});
    invalid([]{Grid({100,1,1},{1e16,0,0},{1e16+2,1,1});});
    const Grid g({2,1,1},{0,0,0},{2,1,1});
    for (const auto c : std::vector<roi::RoiConfig>{{-1,0.5,1},{NAN,0.5,1},{INFINITY,0.5,1},
            {0,-0.1,1},{0,1.1,1},{0,NAN,1},{0,0.5,0},{0,0.5,roi::max_block_count+1}}) invalid([&]{c.validate();});
    invalid([&]{g.id({2,0,0});}); invalid([&]{g.coordinates(2);});
    invalid([&]{g.locate({-0.1,0,0});}); invalid([&]{g.locate({NAN,0,0});});
    invalid([&]{roi::classify(g,{},{{1,0}});});
    invalid([&]{roi::classify(g,{},{{1,2},{0,0}});});
    invalid([&]{roi::rebuild_mask(g,{1});}); invalid([&]{roi::rebuild_mask(g,{2,0});});
    invalid([&]{roi::rebuild_mask(g,{1,0},0,std::vector<roi::Counts>{{1,0}});});
    invalid([&]{roi::rebuild_mask(g,{1,0},0,std::vector<roi::Counts>{{1,2},{0,0}});});
    invalid([&]{roi::summarize(g,{},{{},{}});});
    invalid([&]{roi::summarize(g,{},{{"e","e"},{}});});
    invalid([&]{roi::summarize(g,{},{{""},{}});});
    for (const double weight : {-1.0,static_cast<double>(NAN),static_cast<double>(INFINITY)})
        invalid([&]{roi::summarize(g,{},{{"e"},{{{0,0,0},{0,0,0},weight}}});});
    invalid([&]{roi::summarize(g,{},{{"e"},{{{2,0,0},{0,0,0},1}}});});
    invalid([]{roi::kinetic_energy_J({NAN,0,0});});
    invalid([]{roi::kinetic_energy_J({INFINITY,0,0});});
    invalid([]{roi::kinetic_energy_J({1e308,1e308,1e308});});
    invalid([&]{roi::classify(g,{},{{roi::max_block_count+1,0},{0,0}});});
    CHECK(roi::classify(g,{0,1,1},{{roi::max_block_count,roi::max_block_count-1},{0,0}}) == roi::Mask({0,0}));
    CHECK(roi::classify(g,{0,1,1},{{roi::max_block_count,roi::max_block_count},{0,0}}) == roi::Mask({1,0}));
    const Grid many({2048,1,1},{0,0,0},{2048,1,1});
    bool overflow = false;
    try { roi::rebuild_mask(many,roi::Mask(2048,1),0,
            std::vector<roi::Counts>(2048,{roi::max_block_count,0})); }
    catch (const std::overflow_error&) {overflow = true;}
    CHECK(overflow);
}
void random_graph_oracle() {
    // Independent all-pairs Manhattan adjacency + Floyd-Warshall reachability.
    // No reference neighbor traversal/labels are used to construct the oracle.
    const roi::Grid g({4,3,2},{-2,-3,-4},{2,3,4});
    std::mt19937 rng(0x51A7u);
    for (int trial = 0; trial < 200; ++trial) {
        roi::Mask mask(24);
        for (auto& bit : mask) bit = static_cast<std::uint8_t>((rng()%100) < static_cast<unsigned>(trial%101));
        bool reach[24][24]{};
        for (int i = 0; i < 24; ++i) for (int j = 0; j < 24; ++j) {
            const int distance = std::abs(i%4-j%4)+std::abs((i/4)%3-(j/4)%3)+std::abs(i/12-j/12);
            reach[i][j] = mask[static_cast<std::size_t>(i)] && mask[static_cast<std::size_t>(j)] && distance <= 1;
        }
        for (int k=0;k<24;++k) for (int i=0;i<24;++i) for (int j=0;j<24;++j)
            reach[i][j] = reach[i][j] || (reach[i][k] && reach[k][j]);
        const auto out = roi::rebuild_mask(g,mask);
        for (std::size_t i=0;i<24;++i) for (std::size_t j=0;j<24;++j)
            CHECK(reach[i][j] == (mask[i] && mask[j] && out.labels[i] == out.labels[j]));
        // Independent direct arithmetic on known unit-x, two-unit-y, four-unit-z cells.
        for (const auto& c : out.components) {
            roi::Vec3 mean{0,0,0}, lo{2,3,4}, hi{-2,-3,-4}; std::size_t n=0;
            for (std::size_t b=0;b<24;++b) if (out.labels[b] == c.label) {
                const roi::Vec3 lower{-2+static_cast<double>(b%4),-3+2*static_cast<double>((b/4)%3),
                                       -4+4*static_cast<double>(b/12)};
                ++n;
                for (std::size_t a=0;a<3;++a) {
                    const double width = static_cast<double>(1u << a);
                    mean[a] += lower[a]+width/2;
                    lo[a] = std::min(lo[a],lower[a]); hi[a] = std::max(hi[a],lower[a]+width);
                }
            }
            CHECK(n == c.block_count);
            for (std::size_t a=0;a<3;++a) { close(c.centroid_m[a],mean[a]/static_cast<double>(n)); close(c.lower_m[a],lo[a]); close(c.upper_m[a],hi[a]); }
        }
    }
}
}
int main() {
    try {
        for (const auto& test : std::vector<std::pair<const char*, std::function<void()>>>{
            {"manual topology sequences and metadata",fixtures},{"ROI thresholds and statistics-only change",thresholds_and_statistics},
            {"normalized particles and energy",particles},{"half-open boundaries",grid_boundaries},
            {"invalid inputs and overflow",validation},{"200 seeded independent graph checks",random_graph_oracle}}) {
            test.second(); std::cout << "PASS " << test.first << '\n';
        }
        std::cout << "PASS " << checks << " checks\n";
    } catch (const std::exception& e) { std::cerr << "FAIL " << e.what() << '\n'; return 1; }
}
