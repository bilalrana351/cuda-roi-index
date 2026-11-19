#pragma once
#include "roi/queries.hpp"
#include "roi/tracking.hpp"
#include <memory>

namespace roi::cuda {
// Wall fields include allocation/synchronization/materialization; GPU stream
// elapsed fields overlap wall fields and are not additive to them.
struct QueryTelemetry {
    double wall_ms=0, validation_ms=0, upload_ms=0, gpu_ms=0, materialize_ms=0;
    double overlap_ms=0, host_assembly_ms=0;
    std::size_t h2d_bytes=0, d2h_bytes=0, resident_bytes=0, scratch_bytes=0;
    std::size_t peak_device_bytes=0, examined_blocks=0, directory_entries=0;
    std::size_t candidate_components=0, result_count=0;
};
enum class WindowScan { full, subwindow, directory };
// Immutable owned input; no topology validation or upload in window(). Device
// scratch is per call and counted. Calls must be serialized on a CUDA device.
class GpuQueryIndex {
public:
    GpuQueryIndex(const Grid&, const Index&, QueryTelemetry* setup=nullptr);
    ~GpuQueryIndex();
    GpuQueryIndex(const GpuQueryIndex&)=default;
    GpuQueryIndex& operator=(const GpuQueryIndex&)=default;
    std::vector<BlockId> window(const QueryWindow&, WindowScan, bool components,
                                QueryTelemetry* =nullptr) const;
    const Grid& grid() const;
private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
    friend class GpuLineageTracker;
};
// GPU extracts/counts all positive shared-block pairs. Host assembles IDs,
// degrees and event flags without reading a dense overlap grid. Advances use
// prepared immutable frames (their setup is separate). Failed advances do not
// publish history or consume IDs. Each retained transition uploads edge slots.
class GpuLineageTracker {
public:
    GpuLineageTracker(const GpuQueryIndex&, FrameStamp, TrackingLimits={}, QueryTelemetry* =nullptr);
    ~GpuLineageTracker();
    GpuLineageTracker(const GpuLineageTracker&)=delete;
    GpuLineageTracker& operator=(const GpuLineageTracker&)=delete;
    const TrackingTransition& advance(const GpuQueryIndex&, FrameStamp, QueryTelemetry* =nullptr);
    const std::vector<TrackedFrame>& frames() const;
    const std::vector<TrackingTransition>& transitions() const;
    // GPU per-frame frontier traversal. Source and target are generation-qualified;
    // no persistent-ID or label shortcut across skipped generations.
    std::vector<TrackedComponent> successors(FrameNode, std::size_t target, QueryTelemetry* =nullptr) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace roi::cuda
