#include "roi/cuda.hpp"
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>

namespace roi::cuda {
namespace {
using Id = unsigned int;
static_assert(sizeof(Id) == 4, "device IDs require 32 bits");
constexpr Id background = ~Id{0};
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b-a).count();
}
void checked(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(std::string("CUDA: ")+cudaGetErrorString(code));
}
template<std::size_t N> class Events {
    cudaEvent_t events[N]{};
public:
    explicit Events(bool enabled) {
        if (!enabled) return;
        try { for (auto& e : events) checked(cudaEventCreate(&e)); }
        catch (...) { for (auto e : events) if (e) cudaEventDestroy(e); throw; }
    }
    ~Events() { for (auto e : events) if (e) cudaEventDestroy(e); }
    void record(std::size_t i) { if (events[i]) checked(cudaEventRecord(events[i],0)); }
    double interval(std::size_t a, std::size_t b) const {
        float value = 0;
        if (events[a]) checked(cudaEventElapsedTime(&value,events[a],events[b]));
        return value;
    }
    Events(const Events&) = delete;
    Events& operator=(const Events&) = delete;
};
template<class T> class Buffer {
public:
    T* p = nullptr;
    explicit Buffer(std::size_t n) {
        if (n > std::numeric_limits<std::size_t>::max()/sizeof(T))
            throw std::overflow_error("device buffer size overflow");
        if (n) checked(cudaMalloc(reinterpret_cast<void**>(&p), n*sizeof(T)));
    }
    ~Buffer() { if (p) cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};
struct DeviceGrid {
    Id shape[3];
    double lower[3], upper[3];
};
// A mean rather than a sum avoids overflowing physical coordinate sums.
// Unsigned count overflow propagates through the reduction, including wrap to 0.
struct Aggregate {
    Id blocks = 0;
    unsigned int overflow = 0;
    std::uint64_t total = 0, high = 0;
    double lower[3]{}, upper[3]{}, mean[3]{};
};
struct Combine {
    __host__ __device__ Aggregate operator()(const Aggregate& a, const Aggregate& b) const {
        if (!a.blocks) return b;
        if (!b.blocks) return a;
        Aggregate r;
        r.blocks = a.blocks+b.blocks; // <= grid size <= UINT32_MAX
        r.total = a.total+b.total;
        r.high = a.high+b.high;
        r.overflow = a.overflow | b.overflow | (r.total < a.total) | (r.high < a.high);
        const double weight = static_cast<double>(b.blocks)/static_cast<double>(r.blocks);
        for (int axis=0; axis<3; ++axis) {
            r.lower[axis] = a.lower[axis] < b.lower[axis] ? a.lower[axis] : b.lower[axis];
            r.upper[axis] = a.upper[axis] > b.upper[axis] ? a.upper[axis] : b.upper[axis];
            r.mean[axis] = a.mean[axis] + (b.mean[axis]-a.mean[axis])*weight;
        }
        return r;
    }
};
__global__ void initialize(std::size_t n, std::uint8_t* mask, const Counts* stats,
                           bool classify, double alpha, std::uint64_t minimum,
                           Id* parents, Id* ids) {
    const std::size_t b = static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (b >= n) return;
    if (classify) {
        const auto c = stats[b];
        mask[b] = c.total != 0 && c.total >= minimum &&
                  static_cast<double>(c.high)/static_cast<double>(c.total) >= alpha;
    }
    parents[b] = mask[b] ? static_cast<Id>(b) : background;
    ids[b] = static_cast<Id>(b);
}
// All parent accesses during union/compression are atomic. Roots only decrease;
// CAS links a root to a smaller ID, or retries if another thread changed it.
// There are no cross-block barriers; kernel boundaries order the phases.
__device__ Id root(Id* parents, Id v) {
    Id next = atomicAdd(parents+v, 0u);
    while (next != v) {
        const Id grandparent = atomicAdd(parents+next,0u);
        atomicCAS(parents+v,next,grandparent); // safe path splitting
        v = next; next = grandparent;
    }
    return v;
}
__device__ void unite(Id* parents, Id a, Id b) {
    for (;;) {
        a = root(parents,a); b = root(parents,b);
        if (a == b) return;
        if (a < b) { const Id t=a; a=b; b=t; }
        if (atomicCAS(parents+a,a,b) == a) return;
    }
}
__global__ void connect(std::size_t n, DeviceGrid g, const std::uint8_t* mask, Id* parents) {
    const std::size_t b = static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (b >= n || !mask[b]) return;
    const auto x = b%g.shape[0], y = (b/g.shape[0])%g.shape[1];
    const std::size_t plane = static_cast<std::size_t>(g.shape[0])*g.shape[1];
    // Each undirected face edge exactly once; explicit coordinate boundaries.
    if (x && mask[b-1]) unite(parents,static_cast<Id>(b),static_cast<Id>(b-1));
    if (y && mask[b-g.shape[0]]) unite(parents,static_cast<Id>(b),static_cast<Id>(b-g.shape[0]));
    if (b >= plane && mask[b-plane]) unite(parents,static_cast<Id>(b),static_cast<Id>(b-plane));
}
__global__ void compress(std::size_t n, const std::uint8_t* mask, Id* parents) {
    const std::size_t b = static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (b < n && mask[b]) atomicExch(parents+b,root(parents,static_cast<Id>(b)));
}
__device__ double edge(DeviceGrid g, int axis, Id i) {
    if (i == g.shape[axis]) return g.upper[axis];
    return g.lower[axis]+(g.upper[axis]-g.lower[axis])*
        (static_cast<double>(i)/static_cast<double>(g.shape[axis]));
}
__global__ void geometry(std::size_t n, DeviceGrid g, const Id* sorted_ids,
                         const Id* sorted_roots, const Counts* stats, Aggregate* values) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i >= n) return;
    Aggregate a;
    if (sorted_roots[i] != background) {
        const Id b = sorted_ids[i];
        const Id xyz[3]{b%g.shape[0],(b/g.shape[0])%g.shape[1],
                        b/(g.shape[0]*g.shape[1])};
        a.blocks = 1;
        if (stats) { a.total = stats[b].total; a.high = stats[b].high; }
        for (int axis=0; axis<3; ++axis) {
            a.lower[axis] = edge(g,axis,xyz[axis]);
            a.upper[axis] = edge(g,axis,xyz[axis]+1);
            a.mean[axis] = a.lower[axis]+(a.upper[axis]-a.lower[axis])*0.5;
        }
    }
    values[i] = a;
}
void validate_counts(const Grid& g, const std::vector<Counts>& stats) {
    if (stats.size() != g.size()) throw std::invalid_argument("summary length must match grid");
    for (const auto c : stats) {
        if (c.high > c.total) throw std::invalid_argument("high count exceeds total");
        if (c.total > max_block_count) throw std::invalid_argument("per-block count exceeds binary64 exact-integer range");
    }
}
Index run(const Grid& grid, const Mask* mask, const RoiConfig* config,
          const std::vector<Counts>* stats, std::uint64_t version, Telemetry* telemetry) {
    const auto start = Clock::now();
    if (telemetry) *telemetry = {};
    Telemetry t;
    const auto n = grid.size();
    if (n > background) throw std::invalid_argument("CUDA grid exceeds uint32 ID capacity");
    if (config) config->validate();
    if (mask) {
        if (mask->size() != n) throw std::invalid_argument("mask length must match grid");
        for (auto v : *mask) if (v > 1) throw std::invalid_argument("mask must be binary");
    }
    if (stats) validate_counts(grid,*stats);
    DeviceGrid g{};
    const auto lo = grid.lower(0), hi = grid.upper(n-1);
    for (std::size_t axis=0; axis<3; ++axis) {
        g.shape[axis] = static_cast<Id>(grid.shape()[axis]);
        g.lower[axis] = lo[axis]; g.upper[axis] = hi[axis];
    }
    Index out{Mask(n),std::vector<BlockId>(n),{}};
    std::vector<Id> labels(n), unique;
    std::vector<Aggregate> aggregates;
    const auto pipeline_start = Clock::now();
    {
        const auto event_start = Clock::now();
        Events<5> events(telemetry != nullptr);
        const auto allocation_start = Clock::now();
        if (telemetry) t.cuda_event_setup_ms = ms(event_start,allocation_start);
        Buffer<std::uint8_t> d_mask(n);
        Buffer<Counts> d_stats(stats ? n : 0);
        Buffer<Id> parents(n), sorted_roots(n), ids(n), sorted_ids(n), unique_roots(n), runs(1);
        Buffer<Aggregate> values(n), reduced(n);
        if (telemetry) {
            t.device_allocation_ms = ms(allocation_start,Clock::now());
            t.device_index_bytes = n*(sizeof(std::uint8_t)+2*sizeof(Id)+sizeof(Aggregate))+sizeof(Id);
            t.device_working_bytes = n*(3*sizeof(Id)+sizeof(Aggregate)+(stats ? sizeof(Counts) : 0));
            t.mask_h2d_bytes = mask ? n*sizeof(std::uint8_t) : 0;
            t.counts_h2d_bytes = stats ? n*sizeof(Counts) : 0;
            t.total_h2d_bytes = t.mask_h2d_bytes+t.counts_h2d_bytes;
        }
        if (mask) checked(cudaMemcpy(d_mask.p,mask->data(),n,cudaMemcpyHostToDevice));
        if (stats) checked(cudaMemcpy(d_stats.p,stats->data(),n*sizeof(Counts),cudaMemcpyHostToDevice));
        const auto blocks = static_cast<unsigned>((n+255)/256);
        events.record(0);
        initialize<<<blocks,256>>>(n,d_mask.p,d_stats.p,config != nullptr,config ? config->alpha : 0,
                                   config ? config->minimum_count : 1,parents.p,ids.p);
        checked(cudaGetLastError());
        events.record(1);
        connect<<<blocks,256>>>(n,g,d_mask.p,parents.p); checked(cudaGetLastError());
        compress<<<blocks,256>>>(n,d_mask.p,parents.p); checked(cudaGetLastError());
        events.record(2);
        std::size_t sort_bytes = 0, reduce_bytes = 0;
        checked(cub::DeviceRadixSort::SortPairs(nullptr,sort_bytes,parents.p,sorted_roots.p,ids.p,sorted_ids.p,n));
        checked(cub::DeviceReduce::ReduceByKey(nullptr,reduce_bytes,sorted_roots.p,unique_roots.p,
                                               values.p,reduced.p,runs.p,Combine{},n));
        const auto scratch_start = Clock::now();
        Buffer<std::uint8_t> temporary(std::max(sort_bytes,reduce_bytes));
        if (telemetry) {
            t.device_allocation_ms += ms(scratch_start,Clock::now());
            t.cub_sort_scratch_bytes = sort_bytes;
            t.cub_reduce_scratch_bytes = reduce_bytes;
            t.device_scratch_bytes = std::max(sort_bytes,reduce_bytes);
            t.device_peak_bytes = t.device_index_bytes+t.device_working_bytes+t.device_scratch_bytes;
        }
        events.record(3);
        checked(cub::DeviceRadixSort::SortPairs(temporary.p,sort_bytes,parents.p,sorted_roots.p,ids.p,sorted_ids.p,n));
        geometry<<<blocks,256>>>(n,g,sorted_ids.p,sorted_roots.p,d_stats.p,values.p); checked(cudaGetLastError());
        checked(cub::DeviceReduce::ReduceByKey(temporary.p,reduce_bytes,sorted_roots.p,unique_roots.p,
                                               values.p,reduced.p,runs.p,Combine{},n));
        events.record(4);
        Id run_count = 0;
        checked(cudaMemcpy(&run_count,runs.p,sizeof(Id),cudaMemcpyDeviceToHost));
        unique.resize(run_count); aggregates.resize(run_count);
        checked(cudaMemcpy(out.mask.data(),d_mask.p,n,cudaMemcpyDeviceToHost));
        checked(cudaMemcpy(labels.data(),parents.p,n*sizeof(Id),cudaMemcpyDeviceToHost));
        checked(cudaMemcpy(unique.data(),unique_roots.p,unique.size()*sizeof(Id),cudaMemcpyDeviceToHost));
        checked(cudaMemcpy(aggregates.data(),reduced.p,aggregates.size()*sizeof(Aggregate),cudaMemcpyDeviceToHost));
        checked(cudaDeviceSynchronize());
        if (telemetry) {
            t.initialize_stream_ms = events.interval(0,1);
            t.connectivity_stream_ms = events.interval(1,2);
            t.sort_geometry_reduce_stream_ms = events.interval(3,4);
            t.run_count_d2h_bytes = sizeof(Id);
            t.mask_d2h_bytes = n*sizeof(std::uint8_t);
            t.labels_d2h_bytes = n*sizeof(Id);
            t.unique_roots_d2h_bytes = unique.size()*sizeof(Id);
            t.aggregates_d2h_bytes = aggregates.size()*sizeof(Aggregate);
            t.total_d2h_bytes = t.run_count_d2h_bytes+t.mask_d2h_bytes+t.labels_d2h_bytes+
                                t.unique_roots_d2h_bytes+t.aggregates_d2h_bytes;
        }
    }
    const auto assembly_start = Clock::now();
    for (std::size_t i=0; i<n; ++i) out.labels[i] = labels[i] == background ? inactive : labels[i];
    out.components.reserve(unique.size());
    for (std::size_t i=0; i<unique.size(); ++i) {
        if (unique[i] == background) continue;
        const auto& a = aggregates[i];
        if (a.overflow) throw std::overflow_error("particle count overflow");
        Component c{unique[i],a.blocks,{},{},{},std::nullopt,Component::Status::rebuilt,version};
        for (std::size_t axis=0; axis<3; ++axis) {
            c.lower_m[axis] = a.lower[axis]; c.upper_m[axis] = a.upper[axis]; c.centroid_m[axis] = a.mean[axis];
        }
        if (stats) c.particles = Counts{a.total,a.high};
        out.components.push_back(c);
    }
    const auto end = Clock::now();
    if (telemetry) {
        t.end_to_end_ms = ms(start,end);
        t.gpu_pipeline_ms = ms(pipeline_start,assembly_start);
        t.host_assembly_ms = ms(assembly_start,end);
        t.host_validation_prepare_ms = ms(start,pipeline_start);
        t.host_output_payload_bytes = out.mask.size()*sizeof(std::uint8_t)+
            out.labels.size()*sizeof(BlockId)+out.components.size()*sizeof(Component);
        *telemetry = t;
    }
    return out;
}
} // namespace
Index rebuild_mask(const Grid& g, const Mask& m, std::uint64_t version,
                   const std::optional<std::vector<Counts>>& stats, Telemetry* telemetry) {
    return run(g,&m,nullptr,stats ? &*stats : nullptr,version,telemetry);
}
Index rebuild_summaries(const Grid& g, const RoiConfig& c, const std::vector<Counts>& stats,
                        std::uint64_t version, Telemetry* telemetry) {
    return run(g,nullptr,&c,&stats,version,telemetry);
}
} // namespace roi::cuda
