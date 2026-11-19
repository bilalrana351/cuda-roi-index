#pragma once
#include "roi/reference.hpp"

namespace roi {
// Finite, strictly increasing bounds. Intersection requires positive overlap on
// all three axes; touching faces/edges/corners do not intersect.
struct QueryWindow {
    Vec3 lower_m, upper_m;
    void validate() const;
};

// Safety/semantic boundary for untrusted Index values: checks dense lengths,
// binary masks, canonical six-face partition, sorted directory, exact member
// counts and full-block AABBs, and finite in-bounds centroids. Rebuilds topology;
// this validation cost is deliberately included in every public query below.
// Particle aggregates are checked for high <= total, not recomputed (no summaries).
void validate_query_index(const Grid&, const Index&);

// Exact unique ascending IDs/labels. Partly outside windows are clipped by
// intersection; wholly outside windows and reference-valid empty masks return {}.
std::vector<BlockId> query_blocks_full_scan(const Grid&, const Index&, const QueryWindow&);
std::vector<BlockId> query_blocks_subwindow(const Grid&, const Index&, const QueryWindow&);
std::vector<BlockId> query_components_full_scan(const Grid&, const Index&, const QueryWindow&);
// Directory AABB pruning followed by actual member-block refinement (holes safe).
std::vector<BlockId> query_components(const Grid&, const Index&, const QueryWindow&);
// Owns a validated snapshot. Construction is setup, repeated queries do not
// rebuild topology. Const accessors cannot invalidate the snapshot.
class PreparedQueryIndex {
public:
    PreparedQueryIndex(const Grid&, const Index&);
    const Grid& grid() const { return grid_; }
    const Index& index() const { return index_; }
    std::vector<BlockId> blocks_full_scan(const QueryWindow&) const;
    std::vector<BlockId> blocks_subwindow(const QueryWindow&) const;
    std::vector<BlockId> components_full_scan(const QueryWindow&) const;
    std::vector<BlockId> components_subwindow(const QueryWindow&) const;
    std::vector<BlockId> components(const QueryWindow&) const;
private:
    Grid grid_;
    Index index_;
};
} // namespace roi
