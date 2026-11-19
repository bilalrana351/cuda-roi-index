#include "roi/queries.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace roi {
namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}
bool intersects(const Vec3& lower, const Vec3& upper, const QueryWindow& w) {
    for (std::size_t a = 0; a < 3; ++a)
        if (!(lower[a] < w.upper_m[a] && w.lower_m[a] < upper[a])) return false;
    return true;
}
bool intersects(const Grid& g, BlockId b, const QueryWindow& w) {
    return intersects(g.lower(b), g.upper(b), w);
}
// Binary-search actual rounded Grid edges, avoiding division/floor and epsilons.
// First cell with upper > query.lower; first cell with lower >= query.upper.
std::array<std::size_t, 2> axis_range(const Grid& g, const QueryWindow& w, std::size_t a) {
    const auto n = g.shape()[a];
    auto bound = [&](bool end) {
        std::size_t lo = 0, hi = n;
        while (lo < hi) {
            const auto mid = lo + (hi - lo) / 2;
            std::array<std::size_t, 3> xyz{0,0,0}; xyz[a] = mid;
            const auto b = g.id(xyz);
            const bool before = end ? g.lower(b)[a] < w.upper_m[a]
                                    : g.upper(b)[a] <= w.lower_m[a];
            if (before) lo = mid + 1; else hi = mid;
        }
        return lo;
    };
    return {bound(false), bound(true)};
}
template<class F> void visit_subwindow(const Grid& g, const QueryWindow& w, F f) {
    const auto x = axis_range(g,w,0), y = axis_range(g,w,1), z = axis_range(g,w,2);
    for (auto k = z[0]; k < z[1]; ++k)
        for (auto j = y[0]; j < y[1]; ++j)
            for (auto i = x[0]; i < x[1]; ++i) {
                const auto b = g.id({i,j,k});
                if (intersects(g,b,w)) f(b);
            }
}
void unique_sort(std::vector<BlockId>& result) {
    std::sort(result.begin(),result.end());
    result.erase(std::unique(result.begin(),result.end()),result.end());
}
}
void QueryWindow::validate() const {
    for (std::size_t a = 0; a < 3; ++a)
        require(std::isfinite(lower_m[a]) && std::isfinite(upper_m[a]) &&
                lower_m[a] < upper_m[a], "query bounds must be finite and increasing");
}
void validate_query_index(const Grid& g, const Index& index) {
    require(index.mask.size() == g.size() && index.labels.size() == g.size(),
            "index dense lengths must match grid");
    // Reference rebuild also validates binary masks before any topology access.
    const auto expected = rebuild_mask(g,index.mask);
    require(index.labels == expected.labels, "index labels must be canonical six-face components");
    require(index.components.size() == expected.components.size(), "directory size mismatch");
    for (std::size_t i = 0; i < index.components.size(); ++i) {
        const auto& c = index.components[i]; const auto& e = expected.components[i];
        require(c.label == e.label && c.block_count == e.block_count,
                "directory order/label/member count mismatch");
        require(c.lower_m == e.lower_m && c.upper_m == e.upper_m, "directory AABB mismatch");
        for (std::size_t a = 0; a < 3; ++a)
            require(std::isfinite(c.centroid_m[a]) && c.centroid_m[a] >= c.lower_m[a] &&
                    c.centroid_m[a] <= c.upper_m[a], "invalid directory centroid");
        if (c.particles) require(c.particles->high <= c.particles->total, "invalid aggregate counts");
    }
}
std::vector<BlockId> query_blocks_full_scan(const Grid& g, const Index& index, const QueryWindow& w) {
    w.validate(); validate_query_index(g,index);
    std::vector<BlockId> result;
    for (BlockId b = 0; b < g.size(); ++b)
        if (index.mask[b] && intersects(g,b,w)) result.push_back(b);
    return result;
}
std::vector<BlockId> query_blocks_subwindow(const Grid& g, const Index& index, const QueryWindow& w) {
    w.validate(); validate_query_index(g,index);
    std::vector<BlockId> result;
    visit_subwindow(g,w,[&](BlockId b) { if (index.mask[b]) result.push_back(b); });
    return result;
}
std::vector<BlockId> query_components_full_scan(const Grid& g, const Index& index, const QueryWindow& w) {
    w.validate(); validate_query_index(g,index);
    std::vector<BlockId> result;
    for (BlockId b = 0; b < g.size(); ++b)
        if (index.mask[b] && intersects(g,b,w)) result.push_back(index.labels[b]);
    unique_sort(result); return result;
}
std::vector<BlockId> query_components(const Grid& g, const Index& index, const QueryWindow& w) {
    w.validate(); validate_query_index(g,index);
    std::vector<BlockId> candidates, result;
    for (const auto& c : index.components)
        if (intersects(c.lower_m,c.upper_m,w)) candidates.push_back(c.label);
    visit_subwindow(g,w,[&](BlockId b) {
        if (index.mask[b] && std::binary_search(candidates.begin(),candidates.end(),index.labels[b]))
            result.push_back(index.labels[b]);
    });
    unique_sort(result); return result;
}
PreparedQueryIndex::PreparedQueryIndex(const Grid& g, const Index& i) : grid_(g), index_(i) {
    validate_query_index(grid_,index_);
}
std::vector<BlockId> PreparedQueryIndex::blocks_full_scan(const QueryWindow& w) const {
    w.validate(); std::vector<BlockId> out;
    for (BlockId b=0; b<grid_.size(); ++b)
        if (index_.mask[b] && intersects(grid_,b,w)) out.push_back(b);
    return out;
}
std::vector<BlockId> PreparedQueryIndex::blocks_subwindow(const QueryWindow& w) const {
    w.validate(); std::vector<BlockId> out;
    visit_subwindow(grid_,w,[&](BlockId b) { if(index_.mask[b]) out.push_back(b); });
    return out;
}
std::vector<BlockId> PreparedQueryIndex::components_full_scan(const QueryWindow& w) const {
    w.validate(); std::vector<BlockId> out;
    for (BlockId b=0; b<grid_.size(); ++b)
        if(index_.mask[b] && intersects(grid_,b,w)) out.push_back(index_.labels[b]);
    unique_sort(out); return out;
}
std::vector<BlockId> PreparedQueryIndex::components_subwindow(const QueryWindow& w) const {
    w.validate(); std::vector<BlockId> out;
    visit_subwindow(grid_,w,[&](BlockId b) { if(index_.mask[b]) out.push_back(index_.labels[b]); });
    unique_sort(out); return out;
}
std::vector<BlockId> PreparedQueryIndex::components(const QueryWindow& w) const {
    w.validate(); std::vector<BlockId> candidates,out;
    for(const auto& c:index_.components)
        if(intersects(c.lower_m,c.upper_m,w)) candidates.push_back(c.label);
    visit_subwindow(grid_,w,[&](BlockId b) {
        if(index_.mask[b] && std::binary_search(candidates.begin(),candidates.end(),index_.labels[b]))
            out.push_back(index_.labels[b]);
    });
    unique_sort(out); return out;
}
} // namespace roi
