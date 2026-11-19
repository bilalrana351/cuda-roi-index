#include "roi/cuda.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#ifdef ROI_TELEMETRY_WRAP_CUDA
#include <cuda_runtime_api.h>
#include <unordered_map>
// GNU ld wrappers independently observe explicit CUDA API requests in the test
// executable. Runtime-internal/driver allocations are outside this ledger.
namespace ledger {
std::unordered_map<void*,std::size_t> allocations;
std::uint64_t current=0,peak=0,h2d=0,d2h=0,memset=0,events=0;
}
extern "C" cudaError_t __real_cudaMalloc(void**,std::size_t);
extern "C" cudaError_t __real_cudaFree(void*);
extern "C" cudaError_t __real_cudaMemcpy(void*,const void*,std::size_t,cudaMemcpyKind);
extern "C" cudaError_t __real_cudaMemset(void*,int,std::size_t);
extern "C" cudaError_t __real_cudaEventCreate(cudaEvent_t*);
extern "C" cudaError_t __wrap_cudaMalloc(void** p,std::size_t n) {
    const auto status=__real_cudaMalloc(p,n);
    if (status == cudaSuccess) { ledger::allocations[*p]=n; ledger::current+=n; ledger::peak=std::max(ledger::peak,ledger::current); }
    return status;
}
extern "C" cudaError_t __wrap_cudaFree(void* p) {
    const auto status=__real_cudaFree(p);
    const auto it=ledger::allocations.find(p);
    if (status == cudaSuccess && it != ledger::allocations.end()) { ledger::current-=it->second; ledger::allocations.erase(it); }
    return status;
}
extern "C" cudaError_t __wrap_cudaMemcpy(void* d,const void* s,std::size_t n,cudaMemcpyKind kind) {
    const auto status=__real_cudaMemcpy(d,s,n,kind);
    if (status == cudaSuccess) {
        if (kind == cudaMemcpyHostToDevice) ledger::h2d+=n;
        if (kind == cudaMemcpyDeviceToHost) ledger::d2h+=n;
    }
    return status;
}
extern "C" cudaError_t __wrap_cudaMemset(void* p,int value,std::size_t n) {
    const auto status=__real_cudaMemset(p,value,n);
    if (status == cudaSuccess) ledger::memset+=n;
    return status;
}
extern "C" cudaError_t __wrap_cudaEventCreate(cudaEvent_t* event) {
    const auto status=__real_cudaEventCreate(event);
    if (status == cudaSuccess) ++ledger::events;
    return status;
}
#endif

namespace {
std::size_t checks = 0;
void check(bool ok, const char* expression, int line) {
    ++checks;
    if (!ok) throw std::runtime_error(std::string("line ")+std::to_string(line)+": "+expression);
}
#define CHECK(...) check((__VA_ARGS__), #__VA_ARGS__, __LINE__)
void observe_reset() {
#ifdef ROI_TELEMETRY_WRAP_CUDA
    CHECK(ledger::allocations.empty() && ledger::current == 0);
    ledger::peak=ledger::h2d=ledger::d2h=ledger::memset=ledger::events=0;
#endif
}
template<class T> void observed(const T& t, std::uint64_t events) {
#ifdef ROI_TELEMETRY_WRAP_CUDA
    CHECK(ledger::peak == t.device_peak_bytes);
    CHECK(ledger::current == t.persistent_device_bytes && ledger::allocations.empty());
    CHECK(ledger::h2d == t.total_h2d_bytes && ledger::d2h == t.total_d2h_bytes);
    CHECK(ledger::memset == t.memset_bytes && ledger::events == events);
#else
    (void)t; (void)events;
#endif
}
void time(double v) { CHECK(std::isfinite(v) && v >= 0); }
void times(const roi::cuda::Telemetry& t) {
    for (double v : {t.end_to_end_ms,t.gpu_pipeline_ms,t.host_assembly_ms,
                    t.host_validation_prepare_ms,t.device_allocation_ms,t.cuda_event_setup_ms,
                    t.initialize_stream_ms,t.connectivity_stream_ms,t.sort_geometry_reduce_stream_ms}) time(v);
}
void same(const roi::Grid& g, const roi::Index& a, const roi::Index& b) {
    CHECK(a.mask == b.mask); CHECK(a.labels == b.labels);
    CHECK(a.components.size() == b.components.size());
    const auto lo=g.lower(0),hi=g.upper(g.size()-1);
    for (std::size_t i=0;i<a.components.size();++i) {
        const auto& x=a.components[i]; const auto& y=b.components[i];
        CHECK(x.label == y.label && x.block_count == y.block_count);
        CHECK(x.status == y.status && x.snapshot_version == y.snapshot_version);
        CHECK(x.particles.has_value() == y.particles.has_value());
        if (x.particles) CHECK(x.particles->total == y.particles->total && x.particles->high == y.particles->high);
        for (std::size_t axis=0;axis<3;++axis) {
            const double tol=1e-18+2e-11*std::max({hi[axis]-lo[axis],std::abs(lo[axis]),std::abs(hi[axis])});
            CHECK(std::abs(x.lower_m[axis]-y.lower_m[axis]) <= tol);
            CHECK(std::abs(x.upper_m[axis]-y.upper_m[axis]) <= tol);
            CHECK(std::abs(x.centroid_m[axis]-y.centroid_m[axis]) <= tol);
        }
    }
}
void same_counts(const std::vector<roi::Counts>& a, const std::vector<roi::Counts>& b) {
    CHECK(a.size() == b.size());
    for (std::size_t i=0;i<a.size();++i) CHECK(a[i].total == b[i].total && a[i].high == b[i].high);
}
void reconstruction(const roi::cuda::Telemetry& t, bool mask, bool stats,
                    std::uint64_t runs, const roi::Index& out) {
    // Independent byte ledger for the four-block fixture on the validated ABI:
    // mask=4, each Id array=16, Counts=64, each Aggregate array=384.
    // Aggregate is 2 uint32 + 2 uint64 + 9 doubles = 96 bytes, including ABI padding.
    CHECK(sizeof(roi::Counts) == 16 && sizeof(double) == 8);
    CHECK(t.device_index_bytes == 4+16+16+384+4);
    CHECK(t.device_working_bytes == 16+16+16+384+(stats ? 64 : 0));
    CHECK(t.device_scratch_bytes == std::max(t.cub_sort_scratch_bytes,t.cub_reduce_scratch_bytes));
    CHECK(t.device_scratch_bytes > 0);
    CHECK(t.device_peak_bytes == (stats ? 920 : 856)+t.device_scratch_bytes);
    CHECK(t.persistent_device_bytes == 0);
    CHECK(t.mask_h2d_bytes == (mask ? 4 : 0));
    CHECK(t.counts_h2d_bytes == (stats ? 64 : 0));
    CHECK(t.total_h2d_bytes == (mask ? 4u : 0u)+(stats ? 64u : 0u));
    CHECK(t.run_count_d2h_bytes == 4);
    CHECK(t.mask_d2h_bytes == 4 && t.labels_d2h_bytes == 16);
    CHECK(t.unique_roots_d2h_bytes == runs*4);
    CHECK(t.aggregates_d2h_bytes == runs*96);
    CHECK(t.total_d2h_bytes == 24+runs*100);
    CHECK(t.memset_bytes == 0);
    CHECK(t.host_output_payload_bytes == 4+4*sizeof(roi::BlockId)+out.components.size()*sizeof(roi::Component));
    times(t);
}
void masks() {
    const roi::Grid g({4,1,1},{0,0,0},{4e-6,1e-6,1e-6});
    roi::cuda::Telemetry t{1,2,3}; // Existing aggregate initializer remains valid.
    CHECK(t.device_peak_bytes == 0 && t.initialize_stream_ms == 0);
    for (int repeat=0;repeat<2;++repeat) {
        for (const roi::Mask& m : {roi::Mask{1,1,1,1},roi::Mask{0,0,0,0},roi::Mask{1,0,1,0}}) {
            const auto runs=m == roi::Mask{1,0,1,0} ? 3u : 1u;
            observe_reset();
            const auto out=roi::cuda::rebuild_mask(g,m,9,std::nullopt,&t);
            observed(t,5);
            same(g,out,roi::rebuild_mask(g,m,9));
            observe_reset();
            same(g,out,roi::cuda::rebuild_mask(g,m,9)); // Events disabled: same output.
            observed(t,0);
            reconstruction(t,true,false,runs,out);
            std::vector<roi::Counts> counts;
            for (auto v:m) counts.push_back({2,v ? 2u : 0u});
            observe_reset();
            const auto with_stats=roi::cuda::rebuild_mask(g,m,9,counts,&t);
            observed(t,5);
            same(g,with_stats,roi::rebuild_mask(g,m,9,counts));
            reconstruction(t,true,true,runs,with_stats);
            observe_reset();
            const auto summary=roi::cuda::rebuild_summaries(g,{0,1,1},counts,9,&t);
            observed(t,5);
            same(g,summary,roi::rebuild_summaries(g,{0,1,1},counts,9));
            reconstruction(t,false,true,runs,summary);
        }
    }
    bool rejected=false;
    try { roi::cuda::rebuild_mask(g,{2,0,0,0},0,std::nullopt,&t); }
    catch (const std::invalid_argument&) { rejected=true; }
    CHECK(rejected);
    CHECK(t.end_to_end_ms == 0 && t.device_peak_bytes == 0 && t.total_h2d_bytes == 0 &&
          t.total_d2h_bytes == 0 && t.host_output_payload_bytes == 0 && t.sort_geometry_reduce_stream_ms == 0);
}
void particles() {
    const roi::Grid g({4,1,1},{0,0,0},{4e-6,1e-6,1e-6});
    const roi::RoiConfig c{0,0,1};
    roi::cuda::ParticleTelemetry t;
    // Alternate empty/nonempty, including after full reconstruction, to detect stale fields.
    for (std::size_t n : {2u,0u,4096u,0u,2u}) {
        roi::ParticleSnapshot s{{"electrons"},{}};
        for (std::size_t i=0;i<n;++i) s.particles.push_back({g.center(i%2 ? 2 : 0),{0,0,0},std::nullopt});
        observe_reset();
        const auto counts=roi::cuda::summarize_particles(g,c,s,&t);
        observed(t,n ? 2 : 0);
        same_counts(counts,roi::summarize(g,c,s));
        CHECK(counts[0].total == n/2 && counts[2].total == n/2);
        CHECK(counts[1].total == 0 && counts[3].total == 0);
        CHECK(counts[0].high == 0 && counts[2].high == 0); // Strict E > 0 remains false.
        const auto peak=n ? 48*n+64+4 : 0;
        const std::uint64_t d2h=n ? 64+4 : 0;
        CHECK(t.summary_device_peak_bytes == peak && t.device_peak_bytes == peak);
        CHECK(t.persistent_device_bytes == 0);
        CHECK(t.particle_h2d_bytes == 48*n && t.summary_total_h2d_bytes == 48*n && t.total_h2d_bytes == 48*n);
        CHECK(t.counts_d2h_bytes == (n ? 64 : 0));
        CHECK(t.error_d2h_bytes == (n ? 4 : 0));
        CHECK(t.summary_total_d2h_bytes == d2h && t.total_d2h_bytes == d2h);
        CHECK(t.summary_memset_bytes == (n ? 68 : 0) && t.memset_bytes == (n ? 68 : 0));
        CHECK(t.host_packed_bytes == 48*n && t.host_counts_output_bytes == 64);
        CHECK(t.reconstruction_counts_h2d_bytes == 0 && t.reconstruction.device_peak_bytes == 0);
        CHECK(t.reconstruction.total_h2d_bytes == 0 && t.reconstruction.total_d2h_bytes == 0);
        CHECK(t.reconstruction.initialize_stream_ms == 0 && t.reconstruction.host_output_payload_bytes == 0);
        for (double v : {t.end_to_end_ms,t.host_validation_pack_ms,t.particle_pipeline_ms,
                        t.device_allocation_ms,t.cuda_event_setup_ms,t.bin_energy_count_stream_ms}) time(v);
        if (!n) CHECK(t.device_allocation_ms == 0 && t.cuda_event_setup_ms == 0 && t.bin_energy_count_stream_ms == 0);
        observe_reset();
        const auto out=roi::cuda::rebuild_particles(g,c,s,7,&t);
        observed(t,n ? 7 : 5);
        same(g,out,roi::rebuild_particles(g,c,s,7));
        observe_reset();
        same(g,out,roi::cuda::rebuild_particles(g,c,s,7));
        observed(t,0);
        reconstruction(t.reconstruction,false,true,n ? 3 : 1,out);
        CHECK(t.summary_device_peak_bytes == peak);
        CHECK(t.device_peak_bytes == std::max<std::uint64_t>(peak,t.reconstruction.device_peak_bytes));
        CHECK(t.device_peak_bytes < peak+t.reconstruction.device_peak_bytes || !n);
        CHECK(t.reconstruction_counts_h2d_bytes == 64);
        CHECK(t.total_h2d_bytes == 48*n+64);
        CHECK(t.total_d2h_bytes == d2h+(n ? 324 : 124));
        CHECK(t.memset_bytes == (n ? 68 : 0));
        CHECK(t.host_packed_bytes == 48*n && t.host_counts_output_bytes == 64);
        CHECK(t.persistent_device_bytes == 0);
        if (n == 4096) CHECK(t.device_peak_bytes == peak); // Summary dominates this small reconstruction.
    }
    bool rejected=false;
    try { roi::cuda::summarize_particles(g,c,{{},{}},&t); }
    catch (const std::invalid_argument&) { rejected=true; }
    CHECK(rejected && t.total_h2d_bytes == 0 && t.total_d2h_bytes == 0 && t.device_peak_bytes == 0 &&
          t.summary_device_peak_bytes == 0 && t.reconstruction.device_peak_bytes == 0 && t.bin_energy_count_stream_ms == 0);
}
}
int main() {
    try {
        masks(); particles();
        std::cout << "{\"status\":\"pass\",\"suite\":\"telemetry\",\"checks\":" << checks << "}\n";
    } catch (const std::exception& e) { std::cerr << "FAIL " << e.what() << '\n'; return 1; }
}
