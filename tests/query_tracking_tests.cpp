#include "roi/queries.hpp"
#include "roi/tracking.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
using roi::BlockId;
using roi::Index;
using roi::Grid;
using roi::QueryWindow;
using roi::TrackingEvent;
using E = TrackingEvent;
using Groups = std::vector<std::vector<BlockId>>;
using Nodes = std::vector<std::pair<BlockId,roi::PersistentId>>;
std::size_t checks = 0;
void check(bool ok, const char* expression, int line) {
    ++checks;
    if (!ok) throw std::runtime_error("line " + std::to_string(line) + ": " + expression);
}
#define CHECK(...) check((__VA_ARGS__), #__VA_ARGS__, __LINE__)
template<class Exception = std::invalid_argument, class F> void throws(F f) {
    bool caught = false;
    try { f(); } catch (const Exception&) { caught = true; }
    CHECK(caught);
}
Index frame(const Grid& g, const Groups& groups, std::uint64_t version = 0) {
    roi::Mask mask(g.size(),0);
    std::vector<BlockId> labels(g.size(),roi::inactive);
    for (const auto& group : groups) {
        CHECK(!group.empty());
        CHECK(std::is_sorted(group.begin(),group.end()));
        for (auto b : group) { CHECK(b < g.size()); CHECK(mask[b] == 0); mask[b] = 1; labels[b] = group.front(); }
    }
    auto index = roi::rebuild_mask(g,mask,version);
    CHECK(index.labels == labels); // Expected partitions were specified by the test.
    CHECK(index.components.size() == groups.size());
    return index;
}
Nodes nodes(const roi::TrackedFrame& f) {
    Nodes out;
    for (const auto& c : f.components) out.emplace_back(c.label,c.id);
    return out;
}
Nodes nodes(const std::vector<roi::TrackedComponent>& components) {
    Nodes out;
    for (const auto& c : components) out.emplace_back(c.label,c.id);
    return out;
}
void edges(const roi::TrackingTransition& t, const std::vector<roi::OverlapEdge>& expected) {
    CHECK(t.edges.size() == expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const auto& a = t.edges[i]; const auto& b = expected[i];
        CHECK(a.previous_label == b.previous_label); CHECK(a.current_label == b.current_label);
        CHECK(a.previous_id == b.previous_id); CHECK(a.current_id == b.current_id);
        CHECK(a.shared_blocks == b.shared_blocks); CHECK(a.flags == b.flags);
    }
}
void query(const Grid& g, const Index& index, const QueryWindow& w,
           const std::vector<BlockId>& blocks, const std::vector<BlockId>& labels) {
    CHECK(roi::query_blocks_full_scan(g,index,w) == blocks);
    CHECK(roi::query_blocks_subwindow(g,index,w) == blocks);
    CHECK(roi::query_components_full_scan(g,index,w) == labels);
    CHECK(roi::query_components(g,index,w) == labels);
}
void query_examples() {
    const Grid ring({3,3,1},{0,0,0},{3,3,1});
    const auto index = frame(ring,{{0,1,2,3,5,6,7,8}});
    query(ring,index,{{1,1,0},{2,2,1}},{},{}); // Empty hole inside directory AABB.
    query(ring,index,{{1.2,1.2,0.2},{1.8,1.8,0.8}},{},{});
    query(ring,index,{{0,0,0},{1,1,1}},{0},{0});
    query(ring,index,{{-10,-10,-10},{0,0,0}},{},{}); // Corner touches only.
    query(ring,index,{{-1,0,0},{0,3,1}},{},{}); // Face touches only.
    query(ring,index,{{0,0,1},{3,3,2}},{},{});
    query(ring,index,{{3,0,0},{4,3,1}},{},{});
    query(ring,index,{{10,10,10},{11,11,11}},{},{});
    query(ring,index,{{-10,-10,-10},{1,1,1}},{0},{0});
    query(ring,index,{{-10,-10,-10},{10,10,10}},{0,1,2,3,5,6,7,8},{0});
    query(ring,index,{{0.9,0.9,0},{1.1,1.1,1}},{0,1,3},{0});
    query(ring,frame(ring,{}),{{0,0,0},{3,3,1}},{},{});

    const Grid g({3,3,3},{0,0,0},{3,3,3});
    // Axis faces connect to 0; two corner-contact blocks stay separate.
    const auto faces = frame(g,{{0,1,3,9},{13},{26}});
    query(g,faces,{{0,0,0},{3,3,3}},{0,1,3,9,13,26},{0,13,26});
    query(g,faces,{{1,1,1},{2,2,2}},{13},{13});
    query(g,faces,{{2,2,2},{3,3,3}},{26},{26});
    const Grid no_wrap({3,2,1},{0,0,0},{3,2,1});
    query(no_wrap,frame(no_wrap,{{2},{3}}),{{0,0,0},{3,2,1}},{2,3},{2,3});

    // Micrometre geometry: exact rounded edges and immediate representable neighbors.
    const Grid micro({7,2,2},{-3e-6,-2e-6,1e-6},{8e-6,2e-6,5e-6});
    const auto full = roi::rebuild_mask(micro,roi::Mask(micro.size(),1));
    for (BlockId b = 0; b < micro.size(); ++b)
        query(micro,full,{micro.lower(b),micro.upper(b)},{b},{0});
    const double edge = micro.lower(1)[0];
    const double below = std::nextafter(edge,-INFINITY), above = std::nextafter(edge,INFINITY);
    query(micro,full,{{below,-2e-6,1e-6},{edge,0,3e-6}},{0},{0});
    query(micro,full,{{edge,-2e-6,1e-6},{above,0,3e-6}},{1},{0});
    query(micro,full,{{below,-2e-6,1e-6},{above,0,3e-6}},{0,1},{0});
}
void randomized_query_expected() {
    const Grid g({5,4,3},{-5,-4,-3},{5,4,3}); // Width exactly 2 on all axes.
    const Groups groups{{0,1,5,6},{3,4,8,9},{40,41,42,43,44}};
    const auto index = frame(g,groups);
    std::vector<BlockId> known_labels(g.size(),roi::inactive);
    for (const auto& group : groups) for (auto b : group) known_labels[b] = group.front();
    std::mt19937 rng(0x147A);
    std::uniform_int_distribution<int> coord(-32,32);
    for (int trial = 0; trial < 600; ++trial) {
        QueryWindow w{};
        for (std::size_t a = 0; a < 3; ++a) {
            double l = static_cast<double>(coord(rng))/4, u = static_cast<double>(coord(rng))/4;
            if (l > u) std::swap(l,u);
            if (l == u) u += 0.25;
            w.lower_m[a] = l; w.upper_m[a] = u;
        }
        std::vector<BlockId> blocks, labels;
        // Independent analytic grid coordinates and max/min overlap, no Grid
        // geometry, production intersection or candidate-window calculation.
        for (BlockId b = 0; b < 60; ++b) {
            if (known_labels[b] == roi::inactive) continue;
            const roi::Vec3 lower{-5+2*static_cast<double>(b%5),
                -4+2*static_cast<double>((b/5)%4),-3+2*static_cast<double>(b/20)};
            bool hit = true;
            for (std::size_t a = 0; a < 3; ++a)
                hit = hit && std::max(lower[a],w.lower_m[a]) < std::min(lower[a]+2,w.upper_m[a]);
            if (hit) { blocks.push_back(b); labels.push_back(known_labels[b]); }
        }
        std::sort(labels.begin(),labels.end()); labels.erase(std::unique(labels.begin(),labels.end()),labels.end());
        query(g,index,w,blocks,labels);
    }
}
void splits_merges_generations() {
    const Grid g({5,1,1},{0,0,0},{5,1,1});
    roi::LineageTracker t(g,frame(g,{{0,1,2,3,4}},10),{100,10});
    CHECK(nodes(t.frames()[0]) == Nodes{{0,1}});
    edges(t.advance(g,frame(g,{{0,1},{3,4}},11),{101,11}),
          {{0,0,1,2,2,E::split},{0,3,1,3,2,E::split}});
    CHECK(nodes(t.frames()[1]) == Nodes({{0,2},{3,3}}));
    edges(t.advance(g,frame(g,{{0,1,2,3,4}},12),{102,12}),
          {{0,0,2,4,2,E::merge},{3,0,3,4,2,E::merge}});
    CHECK(nodes(t.successors({0,0},1)) == Nodes({{0,2},{3,3}}));
    CHECK(nodes(t.successors({0,0},2)) == Nodes{{0,4}});
    CHECK(nodes(t.successors({1,3},2)) == Nodes{{0,4}});
    CHECK(nodes(t.successors({1,3},1)) == Nodes{{3,3}});
    const auto& dead = t.advance(g,frame(g,{},13),{103,13});
    edges(dead,{}); CHECK(dead.previous_events.size() == 1);
    CHECK(dead.previous_events[0].id == 4 && dead.previous_events[0].flags == E::disappearance);
    const auto& reborn = t.advance(g,frame(g,{{0}},14),{104,14});
    edges(reborn,{}); CHECK(reborn.current_events[0].flags == E::creation);
    CHECK(nodes(t.frames()[4]) == Nodes{{0,5}});
    CHECK(t.successors({0,0},4).empty()); // Same label 0 must not revive old lineage.
    CHECK(t.successors({2,0},4).empty());
    CHECK(nodes(t.successors({4,0},4)) == Nodes{{0,5}});
    CHECK(t.transitions()[0].previous.timestep == 100 && t.transitions()[0].current.snapshot_version == 11);

    const Grid wide({7,1,1},{0,0,0},{7,1,1});
    roi::LineageTracker multi(wide,frame(wide,{{0,1,2,3,4,5,6}}),{0,0});
    edges(multi.advance(wide,frame(wide,{{0},{2},{4},{6}}),{1,0}),
          {{0,0,1,2,1,E::split},{0,2,1,3,1,E::split},{0,4,1,4,1,E::split},{0,6,1,5,1,E::split}});
    edges(multi.advance(wide,frame(wide,{{0,1,2,3,4,5,6}}),{2,0}),
          {{0,0,2,6,1,E::merge},{2,0,3,6,1,E::merge},{4,0,4,6,1,E::merge},{6,0,5,6,1,E::merge}});
    CHECK(nodes(multi.successors({0,0},2)) == Nodes{{0,6}});
}
void many_to_many() {
    const Grid g({5,3,1},{0,0,0},{5,3,1});
    const Groups rows{{0,1,2,3,4},{10,11,12,13,14}};
    const Groups columns{{0,5,10},{2,7,12},{4,9,14}};
    roi::LineageTracker t(g,frame(g,rows),{0,0});
    const auto flags = E::split | E::merge | E::many_to_many;
    edges(t.advance(g,frame(g,columns),{1,0}),
          {{0,0,1,3,1,flags},{0,2,1,4,1,flags},{0,4,1,5,1,flags},
           {10,0,2,3,1,flags},{10,2,2,4,1,flags},{10,4,2,5,1,flags}});
    edges(t.advance(g,frame(g,rows),{2,0}),
          {{0,0,3,6,1,flags},{0,10,3,7,1,flags},{2,0,4,6,1,flags},
           {2,10,4,7,1,flags},{4,0,5,6,1,flags},{4,10,5,7,1,flags}});
    CHECK(nodes(t.successors({0,10},2)) == Nodes({{0,6},{10,7}}));

    // Sparse 2-to-2 group: every edge in a many-to-many connected group is marked,
    // even edges with only a split or only a merge at their immediate endpoints.
    const Grid sparse({3,3,1},{0,0,0},{3,3,1});
    roi::LineageTracker s(sparse,frame(sparse,{{0,1,2},{6,7,8}}),{0,0});
    edges(s.advance(sparse,frame(sparse,{{0},{2,5,6,7,8}}),{1,0}),
          {{0,0,1,3,1,E::split | E::many_to_many},
           {0,2,1,4,1,flags},{6,2,2,4,3,E::merge | E::many_to_many}});
}
void simultaneous_events() {
    const Grid g({20,3,1},{0,0,0},{20,3,1});
    const Groups old{{0,1,2,3,4},{6,7,8,9,10},{12,13},{15,16},{18},{40,41,42,43,44},{58}};
    const Groups next{{0,20,40},{4,24,44},{6,7},{9,10},{12,13,14,15,16},{39},{58}};
    roi::LineageTracker t(g,frame(g,old),{0,0});
    const auto nm = E::split | E::merge | E::many_to_many;
    const auto& step = t.advance(g,frame(g,next),{1,0});
    edges(step,{{0,0,1,8,1,nm},{0,4,1,9,1,nm},
        {6,6,2,10,2,E::split},{6,9,2,11,2,E::split},
        {12,12,3,12,2,E::merge},{15,12,4,12,2,E::merge},
        {40,0,6,8,1,nm},{40,4,6,9,1,nm},{58,58,7,7,1,E::persistence}});
    CHECK(step.previous_events[4].label == 18 && step.previous_events[4].flags == E::disappearance);
    CHECK(step.current_events[5].label == 39 && step.current_events[5].id == 13 &&
          step.current_events[5].flags == E::creation);
    CHECK(nodes(t.frames()[1]) == Nodes({{0,8},{4,9},{6,10},{9,11},{12,12},{39,13},{58,7}}));
}
void persistence_motion_empty() {
    const Grid g({4,1,1},{0,0,0},{4,1,1});
    auto first = frame(g,{{1,2}},7);
    roi::LineageTracker t(g,first,{10,7});
    auto changed = roi::rebuild_mask(g,first.mask,80,std::vector<roi::Counts>{{0,0},{9,6},{8,5},{0,0}});
    edges(t.advance(g,changed,{20,80}),{{1,1,1,1,2,E::persistence}});
    auto changed_again = roi::rebuild_mask(g,first.mask,2,std::vector<roi::Counts>{{0,0},{40,30},{20,19},{0,0}});
    edges(t.advance(g,changed_again,{30,2}),{{1,1,1,1,2,E::persistence}});
    edges(t.advance(g,frame(g,{{0,1}}),{40,0}),{{1,0,1,1,1,E::persistence}}); // Label changes, ID persists.
    const auto& move = t.advance(g,frame(g,{{2,3}}),{50,0});
    edges(move,{}); CHECK(move.previous_events[0].flags == E::disappearance);
    CHECK(move.current_events[0].flags == E::creation);
    CHECK(nodes(t.frames().back()) == Nodes{{2,2}});
    CHECK(t.successors({0,1},4).empty());
    roi::LineageTracker empty(g,frame(g,{},9),{0,9});
    edges(empty.advance(g,frame(g,{},10),{1,10}),{});
    CHECK(empty.frames()[0].components.empty() && empty.frames()[1].components.empty());
    edges(empty.advance(g,frame(g,{{0},{3}},11),{2,11}),{});
    CHECK(nodes(empty.frames()[2]) == Nodes({{0,1},{3,2}}));
    CHECK(empty.transitions()[1].current_events[0].flags == E::creation);
    edges(empty.advance(g,frame(g,{},12),{3,12}),{});
    CHECK(empty.transitions()[2].previous_events[1].flags == E::disappearance);
}
void contracts() {
    const Grid g({3,1,1},{0,0,0},{3,1,1});
    const auto valid = frame(g,{{0},{2}},5);
    const QueryWindow w{{0,0,0},{3,1,1}};
    for (const QueryWindow bad : std::vector<QueryWindow>{
            {{0,0,0},{0,1,1}},{{1,0,0},{0,1,1}},{{0,NAN,0},{3,1,1}},
            {{0,0,0},{INFINITY,1,1}},{{0,0,-INFINITY},{3,1,1}}}) {
        throws([&]{roi::query_blocks_full_scan(g,valid,bad);});
        throws([&]{roi::query_blocks_subwindow(g,valid,bad);});
        throws([&]{roi::query_components_full_scan(g,valid,bad);});
        throws([&]{roi::query_components(g,valid,bad);});
    }
    std::vector<Index> malformed;
    auto bad = valid; bad.mask.pop_back(); malformed.push_back(bad);
    bad = valid; bad.labels.clear(); malformed.push_back(bad);
    bad = valid; bad.mask[0] = 2; malformed.push_back(bad);
    bad = valid; bad.labels[1] = 0; malformed.push_back(bad);
    bad = valid; bad.labels[0] = roi::inactive; malformed.push_back(bad);
    bad = valid; bad.labels[2] = 0; malformed.push_back(bad); // Disconnected single label.
    bad = valid; bad.labels[0] = roi::inactive-1; malformed.push_back(bad);
    bad = valid; bad.components.clear(); malformed.push_back(bad);
    bad = valid; std::swap(bad.components[0],bad.components[1]); malformed.push_back(bad);
    bad = valid; bad.components[0].label = 2; malformed.push_back(bad);
    bad = valid; bad.components[0].block_count = 100; malformed.push_back(bad);
    bad = valid; bad.components[0].lower_m[0] = -1; malformed.push_back(bad);
    bad = valid; bad.components[0].upper_m[0] = std::nextafter(1.0,0.0); malformed.push_back(bad);
    bad = valid; bad.components[0].centroid_m[0] = NAN; malformed.push_back(bad);
    bad = valid; bad.components[0].centroid_m[0] = 2; malformed.push_back(bad);
    bad = valid; bad.components[0].particles = roi::Counts{1,2}; malformed.push_back(bad);
    for (const auto& index : malformed) {
        throws([&]{roi::query_blocks_full_scan(g,index,w);});
        throws([&]{roi::query_blocks_subwindow(g,index,w);});
        throws([&]{roi::query_components_full_scan(g,index,w);});
        throws([&]{roi::query_components(g,index,w);});
        throws([&]{roi::LineageTracker t(g,index,{0,5});});
    }
    throws([&]{roi::LineageTracker t(g,valid,{0,6});});
    roi::LineageTracker t(g,valid,{10,5});
    throws([&]{t.advance(g,valid,{10,5});});
    throws([&]{t.advance(g,valid,{9,5});});
    throws([&]{t.advance(g,valid,{11,6});});
    throws([&]{t.advance(g,malformed[0],{11,5});});
    const Grid translated({3,1,1},{1,0,0},{4,1,1});
    const Grid reshaped({1,3,1},{0,0,0},{3,1,1});
    const Grid stretched({3,1,1},{0,0,0},{6,1,1});
    for (const auto& other : {translated,reshaped,stretched})
        throws([&]{t.advance(other,frame(other,{{0}},5),{11,5});});
    CHECK(t.frames().size() == 1 && t.transitions().empty());
    const Grid equivalent({3,1,1},{0,0,0},{3,1,1});
    t.advance(equivalent,valid,{11,5}); // Object address is not physical-grid identity.
    throws([&]{t.successors({2,0},1);}); throws([&]{t.successors({0,1},1);});
    throws([&]{t.successors({1,0},0);}); throws([&]{t.successors({0,0},2);});
}
void capacities() {
    const Grid g({3,1,1},{0,0,0},{3,1,1});
    const auto one = frame(g,{{0,1,2}}), two = frame(g,{{0},{2}}), empty = frame(g,{});
    roi::TrackingLimits limits;
    limits.max_frames = 0;
    throws<std::overflow_error>([&]{roi::LineageTracker t(g,empty,{0,0},limits);});
    limits = {}; limits.max_nodes = 0;
    throws<std::overflow_error>([&]{roi::LineageTracker t(g,one,{0,0},limits);});
    limits = {}; limits.max_id = 1;
    throws<std::overflow_error>([&]{roi::LineageTracker t(g,two,{0,0},limits);});
    roi::LineageTracker ids(g,one,{0,0},limits);
    throws<std::overflow_error>([&]{ids.advance(g,two,{1,0});});
    CHECK(ids.frames().size() == 1 && ids.transitions().empty());
    edges(ids.advance(g,one,{1,0}),{{0,0,1,1,3,E::persistence}}); // Failed split consumed no IDs/state.
    ids.advance(g,empty,{2,0});
    throws<std::overflow_error>([&]{ids.advance(g,one,{3,0});});
    CHECK(ids.frames().size() == 3 && ids.frames().back().components.empty());
    limits = {}; limits.max_id = 0;
    roi::LineageTracker no_ids(g,empty,{0,0},limits);
    throws<std::overflow_error>([&]{no_ids.advance(g,one,{1,0});});
    no_ids.advance(g,empty,{1,0});
    limits = {}; limits.max_frames = 1;
    roi::LineageTracker frames(g,one,{0,0},limits);
    throws<std::overflow_error>([&]{frames.advance(g,one,{1,0});});
    limits = {}; limits.max_nodes = 2;
    roi::LineageTracker nodes_limit(g,one,{0,0},limits);
    nodes_limit.advance(g,one,{1,0});
    throws<std::overflow_error>([&]{nodes_limit.advance(g,one,{2,0});});
    CHECK(nodes_limit.frames().size() == 2);
    limits = {}; limits.max_edges = 1;
    roi::LineageTracker edge_limit(g,one,{0,0},limits);
    throws<std::overflow_error>([&]{edge_limit.advance(g,two,{1,0});});
    CHECK(edge_limit.frames().size() == 1);
    edges(edge_limit.advance(g,one,{1,0}),{{0,0,1,1,3,E::persistence}});
    throws<std::overflow_error>([&]{edge_limit.advance(g,one,{2,0});});
    CHECK(edge_limit.frames().size() == 2);
    edge_limit.advance(g,empty,{2,0}); // No edge capacity needed for death.
}
Groups runs(unsigned mask) {
    Groups groups;
    for (BlockId b = 0; b < 5; ++b) {
        if ((mask & (1u << b)) == 0) continue;
        if (b == 0 || (mask & (1u << (b-1))) == 0) groups.push_back({});
        groups.back().push_back(b);
    }
    return groups;
}
void exhaustive_small_overlap() {
    const Grid g({5,1,1},{0,0,0},{5,1,1});
    // Independent interval/run partitions and all-pairs set intersections for
    // all 32x32 transitions; no block-to-label join from the implementation.
    for (unsigned a = 0; a < 32; ++a) for (unsigned b = 0; b < 32; ++b) {
        const auto old = runs(a), next = runs(b);
        roi::LineageTracker t(g,frame(g,old),{0,0});
        const auto& step = t.advance(g,frame(g,next),{1,0});
        std::vector<std::vector<std::size_t>> overlap(old.size(),std::vector<std::size_t>(next.size(),0));
        std::vector<std::size_t> od(old.size(),0), nd(next.size(),0);
        for (std::size_t i = 0; i < old.size(); ++i) for (std::size_t j = 0; j < next.size(); ++j) {
            std::vector<BlockId> common;
            std::set_intersection(old[i].begin(),old[i].end(),next[j].begin(),next[j].end(),std::back_inserter(common));
            overlap[i][j] = common.size();
            if (!common.empty()) { ++od[i]; ++nd[j]; }
        }
        roi::PersistentId last = static_cast<roi::PersistentId>(old.size());
        std::vector<roi::PersistentId> ids(next.size(),0);
        for (std::size_t j = 0; j < next.size(); ++j) {
            for (std::size_t i = 0; i < old.size(); ++i)
                if (overlap[i][j] && od[i] == 1 && nd[j] == 1) ids[j] = i+1;
            if (ids[j] == 0) ids[j] = ++last;
            CHECK(t.frames()[1].components[j].id == ids[j]);
            CHECK(roi::has_event(step.current_events[j].flags,E::creation) == (nd[j] == 0));
        }
        std::size_t edge = 0;
        for (std::size_t i = 0; i < old.size(); ++i) {
            CHECK(roi::has_event(step.previous_events[i].flags,E::disappearance) == (od[i] == 0));
            for (std::size_t j = 0; j < next.size(); ++j) if (overlap[i][j]) {
                CHECK(edge < step.edges.size()); const auto& e = step.edges[edge++];
                CHECK(e.previous_label == old[i].front() && e.current_label == next[j].front());
                CHECK(e.previous_id == i+1 && e.current_id == ids[j]);
                CHECK(e.shared_blocks == overlap[i][j]);
                CHECK(roi::has_event(e.flags,E::split) == (od[i] > 1));
                CHECK(roi::has_event(e.flags,E::merge) == (nd[j] > 1));
                CHECK(roi::has_event(e.flags,E::persistence) == (od[i] == 1 && nd[j] == 1));
            }
        }
        CHECK(edge == step.edges.size());
    }
}
}
int main() {
    try {
        query_examples(); randomized_query_expected(); splits_merges_generations();
        many_to_many(); simultaneous_events(); persistence_motion_empty(); contracts();
        capacities(); exhaustive_small_overlap();
        std::cout << checks << " query/tracking checks passed (9 groups)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "query/tracking test failure: " << e.what() << '\n';
        return 1;
    }
}
