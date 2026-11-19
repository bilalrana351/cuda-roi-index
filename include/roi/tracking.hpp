#pragma once
#include "roi/reference.hpp"

namespace roi {
using PersistentId = std::uint64_t; // 0 reserved; IDs never recycled by a tracker.
struct FrameStamp {
    std::uint64_t timestep;
    std::uint64_t snapshot_version; // Must match every directory record; arbitrary tag.
};
struct TrackedComponent { BlockId label; PersistentId id; };
struct TrackedFrame {
    FrameStamp stamp;
    std::vector<TrackedComponent> components; // Ascending frame-local label.
};
enum class TrackingEvent : std::uint8_t {
    none = 0, creation = 1, disappearance = 2, persistence = 4,
    split = 8, merge = 16, many_to_many = 32
};
constexpr TrackingEvent operator|(TrackingEvent a, TrackingEvent b) {
    return static_cast<TrackingEvent>(static_cast<unsigned>(a) | static_cast<unsigned>(b));
}
constexpr bool has_event(TrackingEvent flags, TrackingEvent event) {
    return (static_cast<unsigned>(flags) & static_cast<unsigned>(event)) != 0;
}
struct ComponentEvent {
    BlockId label;
    PersistentId id;
    TrackingEvent flags;
};
struct OverlapEdge {
    BlockId previous_label, current_label;
    PersistentId previous_id, current_id;
    std::size_t shared_blocks;
    TrackingEvent flags;
};
struct TrackingTransition {
    FrameStamp previous, current;
    std::vector<OverlapEdge> edges; // Sorted (previous_label, current_label).
    std::vector<ComponentEvent> previous_events, current_events; // Label order.
};
struct TrackingLimits {
    std::size_t max_frames = std::numeric_limits<std::size_t>::max();
    std::size_t max_nodes = std::numeric_limits<std::size_t>::max(); // Across all frames.
    std::size_t max_edges = std::numeric_limits<std::size_t>::max(); // Across all steps.
    PersistentId max_id = std::numeric_limits<PersistentId>::max();
};
struct FrameNode { std::size_t frame; BlockId label; };

// CPU overlap oracle, not particle identity. Constructor starts frame zero.
// Caller attests every Index was built on the supplied physical Grid: Index
// itself has no grid provenance. Each call validates topology/AABBs and compares
// grid shape and exact domain bounds. Grid changes require a new tracker.
class LineageTracker {
public:
    LineageTracker(const Grid&, const Index&, FrameStamp, TrackingLimits = {});
    // Timestep strictly increases; version is a caller tag, not an ID/counter.
    // Capacity/validation/allocation failure leaves logical state unchanged.
    const TrackingTransition& advance(const Grid&, const Index&, FrameStamp);
    const std::vector<TrackedFrame>& frames() const { return frames_; }
    const std::vector<TrackingTransition>& transitions() const { return transitions_; }
    // Reachable nodes at target frame, including all split/merge descendants.
    // target==source returns the node itself; a dead lineage returns {}.
    std::vector<TrackedComponent> successors(FrameNode source, std::size_t target_frame) const;
private:
    Grid grid_;
    TrackingLimits limits_;
    PersistentId last_id_ = 0;
    std::size_t node_count_ = 0, edge_count_ = 0;
    std::vector<BlockId> previous_labels_;
    std::vector<TrackedFrame> frames_;
    std::vector<TrackingTransition> transitions_;
};
} // namespace roi
