#pragma once
#include "roi/reference.hpp"

namespace roi::cuda {
// B2 full reconstruction from host masks, summaries, or normalized particles.
// Device IDs are uint32_t with UINT32_MAX reserved for background; grids must
// contain <= UINT32_MAX blocks. Returned labels retain the CPU BlockId contract.
// All GPU work is synchronized before return. Host validation, allocation,
// transfers, CUB workspace allocation, and directory assembly are included in
// end_to_end_ms. See docs/TELEMETRY.md for scope and benchmark interpretation.
struct Telemetry {
    double end_to_end_ms = 0;
    double gpu_pipeline_ms = 0; // Wall time: device alloc/free, H2D, kernels/CUB, D2H, host gaps.
    double host_assembly_ms = 0;
    double host_validation_prepare_ms = 0;
    double device_allocation_ms = 0; // Host wall intervals inside the pipeline.
    double cuda_event_setup_ms = 0;
    // Default-stream elapsed intervals; may include host enqueue gaps.
    double initialize_stream_ms = 0;
    double connectivity_stream_ms = 0;
    double sort_geometry_reduce_stream_ms = 0;
    // Explicit cudaMalloc requested bytes, excluding runtime/allocator overhead.
    // Index: mask, parents, unique_roots, reduced, runs (full capacities).
    // Working: optional Counts, sorted_roots, ids, sorted_ids, values.
    std::uint64_t device_index_bytes = 0;
    std::uint64_t device_working_bytes = 0;
    std::uint64_t device_scratch_bytes = 0; // max of the two CUB requests below.
    std::uint64_t device_peak_bytes = 0;
    std::uint64_t persistent_device_bytes = 0; // Stateless: zero after return.
    std::uint64_t cub_sort_scratch_bytes = 0;
    std::uint64_t cub_reduce_scratch_bytes = 0;
    std::uint64_t mask_h2d_bytes = 0;
    std::uint64_t counts_h2d_bytes = 0;
    std::uint64_t run_count_d2h_bytes = 0;
    std::uint64_t mask_d2h_bytes = 0;
    std::uint64_t labels_d2h_bytes = 0;
    std::uint64_t unique_roots_d2h_bytes = 0; // Includes background if copied.
    std::uint64_t aggregates_d2h_bytes = 0; // Includes background if copied.
    std::uint64_t total_h2d_bytes = 0;
    std::uint64_t total_d2h_bytes = 0;
    std::uint64_t memset_bytes = 0;
    // Host logical payload by size(), excluding vector capacity/allocator costs.
    std::uint64_t host_output_payload_bytes = 0;
};
Index rebuild_mask(const Grid&, const Mask&, std::uint64_t snapshot_version = 0,
                   const std::optional<std::vector<Counts>>& statistics = std::nullopt,
                   Telemetry* telemetry = nullptr);
Index rebuild_summaries(const Grid&, const RoiConfig&, const std::vector<Counts>&,
                        std::uint64_t snapshot_version = 0, Telemetry* telemetry = nullptr);
// Particle timing includes host species/weight validation and packing. Each
// particle's six SI doubles are packed once and transferred once. Reconstruction
// reuses rebuild_summaries: dense Counts make a measured D2H then H2D round trip.
struct ParticleTelemetry {
    double end_to_end_ms = 0;
    double host_validation_pack_ms = 0;
    double particle_pipeline_ms = 0; // Wall: alloc/free, H2D, bin/energy, D2H.
    std::uint64_t particle_h2d_bytes = 0;
    std::uint64_t counts_d2h_bytes = 0;
    std::uint64_t reconstruction_counts_h2d_bytes = 0;
    Telemetry reconstruction;
    double device_allocation_ms = 0; // Summary only; reconstruction is nested.
    double cuda_event_setup_ms = 0; // Summary only.
    double bin_energy_count_stream_ms = 0; // Summary default-stream interval.
    std::uint64_t summary_device_peak_bytes = 0;
    std::uint64_t device_peak_bytes = 0; // max(summary, reconstruction) for rebuild.
    std::uint64_t persistent_device_bytes = 0;
    std::uint64_t error_d2h_bytes = 0;
    std::uint64_t summary_total_h2d_bytes = 0;
    std::uint64_t summary_total_d2h_bytes = 0;
    std::uint64_t summary_memset_bytes = 0;
    // Totals cover the whole called API; rebuild adds nested reconstruction.
    std::uint64_t total_h2d_bytes = 0;
    std::uint64_t total_d2h_bytes = 0;
    std::uint64_t memset_bytes = 0;
    std::uint64_t host_packed_bytes = 0;
    std::uint64_t host_counts_output_bytes = 0;
};
std::vector<Counts> summarize_particles(const Grid&, const RoiConfig&,
                                      const ParticleSnapshot&, ParticleTelemetry* = nullptr);
Index rebuild_particles(const Grid&, const RoiConfig&, const ParticleSnapshot&,
                        std::uint64_t snapshot_version = 0, ParticleTelemetry* = nullptr);
} // namespace roi::cuda
