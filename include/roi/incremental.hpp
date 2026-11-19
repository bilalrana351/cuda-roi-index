#pragma once
#include "roi/reference.hpp"
#include <memory>

namespace roi::cuda {
enum class IncrementalMode { always_full, repair, adaptive };
enum class IncrementalPath { initial_full, forced_full, adaptive_full, repair, statistics_only };
const char* incremental_path_name(IncrementalPath) noexcept;
struct IncrementalPolicy {
    IncrementalMode mode = IncrementalMode::adaptive;
    // Uncalibrated rule: rebuild when surviving repair blocks / grid blocks > threshold.
    double repair_fraction_threshold = 0.25;
};
struct IncrementalTelemetry {
    IncrementalMode mode = IncrementalMode::adaptive;
    IncrementalPath path = IncrementalPath::initial_full;
    bool initialized_before = false;
    double repair_fraction_threshold = 0, repair_fraction = 0;
    std::size_t activations = 0, deletions = 0, repair_blocks = 0, connectivity_blocks = 0;
    std::size_t affected_old_components = 0, affected_old_blocks = 0;
    std::vector<std::size_t> affected_old_sizes; // Ascending old canonical label order.
    std::size_t reused_components = 0, repaired_components = 0;
    std::uint64_t h2d_bytes = 0, d2h_bytes = 0;
    // Device allocations only. Resident topology: two masks + canonical labels.
    // Scratch is retained capacity, including dense lookup, counts upload, CUB workspace.
    std::uint64_t resident_bytes = 0, scratch_bytes = 0, peak_device_bytes = 0;
    std::uint64_t host_directory_bytes = 0;
    double end_to_end_ms = 0, allocation_wall_ms = 0, input_wall_ms = 0;
    double selection_wall_ms = 0, materialization_wall_ms = 0, host_metadata_wall_ms = 0;
    // CUDA event stream elapsed times; may include host submission gaps, CUB and copies.
    double classification_gpu_ms = 0, selection_gpu_ms = 0;
    double connectivity_gpu_ms = 0, geometry_gpu_ms = 0;
};
// Fixed grid and CUDA device; independent per-instance buffers and nonblocking stream.
// Methods on one instance must be serialized by the caller. All returned work is synced.
// Invalid host inputs preserve state. Any failure after device work begins invalidates
// topology; the next valid update rebuilds. reset() invalidates without releasing capacity.
// Component::Status stays rebuilt; path provenance is exclusively in telemetry.
class IncrementalIndex {
public:
    explicit IncrementalIndex(const Grid&, IncrementalPolicy = {});
    ~IncrementalIndex();
    IncrementalIndex(const IncrementalIndex&) = delete;
    IncrementalIndex& operator=(const IncrementalIndex&) = delete;
    void reset() noexcept;
    bool initialized() const noexcept;
    void set_policy(IncrementalPolicy);
    Index update_mask(const Mask&, std::uint64_t snapshot_version = 0,
                      const std::optional<std::vector<Counts>>& statistics = std::nullopt,
                      IncrementalTelemetry* = nullptr);
    Index update_summaries(const RoiConfig&, const std::vector<Counts>&,
                           std::uint64_t snapshot_version = 0, IncrementalTelemetry* = nullptr);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace roi::cuda
