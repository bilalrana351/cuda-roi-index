#pragma once
#include "roi/reference.hpp"
#include <memory>

namespace roi::cuda {
enum class CachePolicy { lru, decayed_activity };
const char* cache_policy_name(CachePolicy) noexcept;
struct CacheConfig {
    std::array<std::size_t,3> page_shape{8,8,8};
    std::uint64_t budget_bytes = 0; // Persistent payload + control; scratch separate.
    CachePolicy policy = CachePolicy::lru;
    std::uint64_t decay_interval = 64; // Requests; scores halve before this request.
};
struct CacheLayout {
    std::size_t page_count=0, page_cells=0, slot_count=0;
    std::uint64_t record_bytes=0, page_bytes=0, logical_payload_bytes=0;
    std::uint64_t payload_bytes=0, control_bytes=0, scratch_bytes=0, peak_device_bytes=0;
    std::uint64_t host_backing_bytes=0, host_control_bytes=0, host_page_staging_bytes=0;
};
struct CacheTelemetry {
    std::uint64_t references=0, hits=0, misses=0, evictions=0, dirty_writebacks=0;
    std::uint64_t h2d_bytes=0, d2h_bytes=0, avoided_payload_h2d_bytes=0;
    std::uint64_t changed_pages=0, recomputed_pages=0, reused_topology_pages=0;
    std::uint64_t acquisitions_checked=0, peak_persistent_bytes=0;
    std::uint64_t host_output_bytes=0, host_stitch_scratch_bytes=0, host_input_scratch_bytes=0;
    CacheLayout memory;
    double total_ms=0, host_scan_ms=0, host_schedule_ms=0, transfer_wall_ms=0;
    double local_gpu_ms=0, host_stitch_ms=0, host_metadata_ms=0, materialization_ms=0;
};
struct CachePageState {
    std::uint64_t version=0, host_version=0, topology_version=0;
    bool resident=false, dirty=false, pinned=false;
};
struct CachePage {
    // Padded x-fastest page layout. Invalid edge cells always zero/inactive.
    Mask mask;
    std::vector<BlockId> labels; // Page-local component's minimum GLOBAL member ID.
    std::optional<std::vector<Counts>> statistics;
    CachePageState state;
};
// Hybrid B4: changed-page GPU CCL, CPU full boundary stitch/metadata assembly.
// No full-domain device index. One instance/stream/device, caller-serialized.
// Invalid arguments preserve state; CUDA/mutation failures invalidate all pages;
// the next update_mask recovers. Snapshot provenance is distinct from page versions.
class CacheIndex {
public:
    static CacheLayout layout(const Grid&, CacheConfig); // No CUDA calls; rejects <1 slot.
    explicit CacheIndex(const Grid&, CacheConfig);
    ~CacheIndex();
    CacheIndex(const CacheIndex&)=delete;
    CacheIndex& operator=(const CacheIndex&)=delete;
    CacheLayout memory() const;
    bool initialized() const noexcept;
    CachePageState page_state(std::size_t page) const;
    std::array<std::size_t,3> page_origin(std::size_t page) const;
    Index update_mask(const Mask&, std::uint64_t snapshot_version=0,
                      const std::optional<std::vector<Counts>>& = std::nullopt,
                      CacheTelemetry* = nullptr);
    // Classification is CPU-backed, counted in host_scan_ms, then same page engine.
    Index update_summaries(const RoiConfig&, const std::vector<Counts>&,
                          std::uint64_t snapshot_version=0, CacheTelemetry* = nullptr);
    // Explicit deferred page update, for dirty-eviction/reuse traces. Requires an
    // initialized engine; padded input and statistics presence must match it.
    // Leaves new data dirty on device. No-op writes preserve page/topology versions.
    void write_page(std::size_t page, const Mask& padded_mask,
                    const std::optional<std::vector<Counts>>& padded_statistics=std::nullopt,
                    CacheTelemetry* = nullptr);
    // A real bounded device access: consumes cached payload and downloads one page.
    CachePage read_page(std::size_t page, CacheTelemetry* = nullptr);
    void flush(CacheTelemetry* = nullptr);
    Index materialize(std::uint64_t snapshot_version=0, CacheTelemetry* = nullptr);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace roi::cuda
