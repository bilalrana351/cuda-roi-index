#include "roi/tracking.hpp"
#include "roi/queries.hpp"
#include <algorithm>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <utility>

namespace roi {
namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}
void capacity(std::size_t used, std::size_t extra, std::size_t limit) {
    if (used > limit || extra > limit - used)
        throw std::overflow_error("lineage state capacity exceeded");
}
void validate_frame(const Grid& g, const Index& index, FrameStamp stamp) {
    validate_query_index(g,index);
    for (const auto& c : index.components)
        require(c.snapshot_version == stamp.snapshot_version, "frame/directory version mismatch");
}
std::size_t position(const TrackedFrame& frame, BlockId label) {
    const auto it = std::lower_bound(frame.components.begin(),frame.components.end(),label,
        [](const TrackedComponent& c, BlockId l) { return c.label < l; });
    require(it != frame.components.end() && it->label == label, "unknown frame-local component");
    return static_cast<std::size_t>(it - frame.components.begin());
}
struct Groups {
    std::vector<std::size_t> parent;
    explicit Groups(std::size_t n) : parent(n) { std::iota(parent.begin(),parent.end(),0); }
    std::size_t root(std::size_t n) {
        while (parent[n] != n) { parent[n] = parent[parent[n]]; n = parent[n]; }
        return n;
    }
    void join(std::size_t a, std::size_t b) { parent[root(a)] = root(b); }
};
void check_ids(PersistentId last, std::size_t fresh, PersistentId limit) {
    if (last > limit || static_cast<std::uintmax_t>(fresh) > limit - last)
        throw std::overflow_error("persistent ID capacity exceeded");
}
}
LineageTracker::LineageTracker(const Grid& g, const Index& index, FrameStamp stamp, TrackingLimits limits)
    : grid_(g), limits_(limits) {
    validate_frame(g,index,stamp);
    capacity(0,1,limits_.max_frames);
    capacity(0,index.components.size(),limits_.max_nodes);
    check_ids(0,index.components.size(),limits_.max_id);
    TrackedFrame frame{stamp,{}};
    frame.components.reserve(index.components.size());
    for (const auto& c : index.components) frame.components.push_back({c.label,++last_id_});
    previous_labels_ = index.labels;
    frames_.push_back(std::move(frame));
    node_count_ = index.components.size();
}
const TrackingTransition& LineageTracker::advance(const Grid& g, const Index& index, FrameStamp stamp) {
    require(g.shape() == grid_.shape() && g.lower(0) == grid_.lower(0) &&
            g.upper(g.size()-1) == grid_.upper(grid_.size()-1), "tracking grid changed");
    require(stamp.timestep > frames_.back().stamp.timestep, "tracking timestep must strictly increase");
    validate_frame(g,index,stamp);
    capacity(frames_.size(),1,limits_.max_frames);
    capacity(node_count_,index.components.size(),limits_.max_nodes);
    capacity(frames_.size(),1,frames_.max_size());
    capacity(transitions_.size(),1,transitions_.max_size());
    const auto& old = frames_.back();
    TrackedFrame next{stamp,{}};
    next.components.reserve(index.components.size());
    for (const auto& c : index.components) next.components.push_back({c.label,0});
    const auto nold = old.components.size(), nnew = next.components.size();
    capacity(nold,nnew,std::numeric_limits<std::size_t>::max());
    using Pair = std::pair<std::size_t,std::size_t>;
    std::map<Pair,std::size_t> counts;
    for (BlockId b = 0; b < g.size(); ++b) {
        if (previous_labels_[b] == inactive || index.labels[b] == inactive) continue;
        const Pair pair{position(old,previous_labels_[b]),position(next,index.labels[b])};
        auto it = counts.find(pair);
        if (it == counts.end()) {
            capacity(edge_count_,counts.size(),limits_.max_edges);
            capacity(edge_count_ + counts.size(),1,limits_.max_edges);
            it = counts.emplace(pair,0).first;
        }
        // Each grid block contributes at most once; g.size() excludes sentinel.
        ++it->second;
    }
    std::vector<std::size_t> outdegree(nold,0), indegree(nnew,0);
    std::vector<std::size_t> sole_predecessor(nnew,0);
    Groups groups(nold+nnew);
    for (const auto& entry : counts) {
        const auto a = entry.first.first, b = entry.first.second;
        ++outdegree[a]; ++indegree[b]; sole_predecessor[b] = a;
        groups.join(a,nold+b);
    }
    std::vector<std::size_t> old_group_size(nold+nnew,0), new_group_size(nold+nnew,0);
    for (std::size_t a = 0; a < nold; ++a) ++old_group_size[groups.root(a)];
    for (std::size_t b = 0; b < nnew; ++b) ++new_group_size[groups.root(nold+b)];
    std::size_t fresh = 0;
    for (std::size_t b = 0; b < nnew; ++b)
        if (!(indegree[b] == 1 && outdegree[sole_predecessor[b]] == 1)) ++fresh;
    check_ids(last_id_,fresh,limits_.max_id);
    auto last = last_id_;
    for (std::size_t b = 0; b < nnew; ++b)
        next.components[b].id = indegree[b] == 1 && outdegree[sole_predecessor[b]] == 1
            ? old.components[sole_predecessor[b]].id : ++last;

    TrackingTransition transition{old.stamp,stamp,{},{},{}};
    transition.edges.reserve(counts.size());
    for (std::size_t a = 0; a < nold; ++a)
        transition.previous_events.push_back({old.components[a].label,old.components[a].id,
            outdegree[a] == 0 ? TrackingEvent::disappearance : TrackingEvent::none});
    for (std::size_t b = 0; b < nnew; ++b)
        transition.current_events.push_back({next.components[b].label,next.components[b].id,
            indegree[b] == 0 ? TrackingEvent::creation : TrackingEvent::none});
    for (const auto& entry : counts) {
        const auto a = entry.first.first, b = entry.first.second;
        auto flags = TrackingEvent::none;
        if (outdegree[a] == 1 && indegree[b] == 1) flags = flags | TrackingEvent::persistence;
        if (outdegree[a] > 1) flags = flags | TrackingEvent::split;
        if (indegree[b] > 1) flags = flags | TrackingEvent::merge;
        const auto root = groups.root(a);
        if (old_group_size[root] > 1 && new_group_size[root] > 1)
            flags = flags | TrackingEvent::many_to_many;
        const auto& p = old.components[a]; const auto& c = next.components[b];
        transition.edges.push_back({p.label,c.label,p.id,c.id,entry.second,flags});
        transition.previous_events[a].flags = transition.previous_events[a].flags | flags;
        transition.current_events[b].flags = transition.current_events[b].flags | flags;
    }
    // Prepare every potentially throwing allocation before publishing state.
    auto labels = index.labels;
    frames_.reserve(frames_.size()+1);
    transitions_.reserve(transitions_.size()+1);
    frames_.push_back(std::move(next));
    transitions_.push_back(std::move(transition));
    previous_labels_.swap(labels);
    last_id_ = last;
    node_count_ += index.components.size();
    edge_count_ += counts.size();
    return transitions_.back();
}
std::vector<TrackedComponent> LineageTracker::successors(FrameNode source, std::size_t target) const {
    require(source.frame < frames_.size() && target < frames_.size() && target >= source.frame,
            "invalid lineage frame range");
    (void)position(frames_[source.frame],source.label);
    std::set<BlockId> reachable{source.label};
    for (auto f = source.frame; f < target && !reachable.empty(); ++f) {
        std::set<BlockId> next;
        for (const auto& edge : transitions_[f].edges)
            if (reachable.count(edge.previous_label)) next.insert(edge.current_label);
        reachable.swap(next);
    }
    std::vector<TrackedComponent> result;
    for (const auto& c : frames_[target].components)
        if (reachable.count(c.label)) result.push_back(c);
    return result;
}
} // namespace roi
