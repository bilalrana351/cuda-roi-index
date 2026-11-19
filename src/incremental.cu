#include "roi/incremental.hpp"
#include <cuda_runtime.h>
#include <cub/device/device_select.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace roi::cuda {
namespace {
using Id = unsigned int;
constexpr Id background = ~Id{0};
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double,std::milli>(b-a).count();
}
void checked(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("incremental CUDA: ")+cudaGetErrorString(e));
}
void launch_checked() { checked(cudaGetLastError()); }
unsigned blocks(std::size_t n) { return static_cast<unsigned>((n+255)/256); }
void validate_policy(IncrementalPolicy p) {
    if (p.mode != IncrementalMode::always_full && p.mode != IncrementalMode::repair &&
        p.mode != IncrementalMode::adaptive) throw std::invalid_argument("invalid incremental mode");
    if (!std::isfinite(p.repair_fraction_threshold) || p.repair_fraction_threshold < 0 ||
        p.repair_fraction_threshold > 1) throw std::invalid_argument("repair threshold must be in [0,1]");
}
void validate_counts(std::size_t n, const std::vector<Counts>* s) {
    if (!s) return;
    if (s->size() != n) throw std::invalid_argument("summary length must match grid");
    for (const auto c : *s) {
        if (c.high > c.total || c.total > max_block_count)
            throw std::invalid_argument("invalid per-block counts");
    }
}
// Owned on the construction device; cleanup also works after caller device switches.
struct DeviceScope {
    int previous = 0; bool changed = false;
    explicit DeviceScope(int device) noexcept {
        if (cudaGetDevice(&previous) == cudaSuccess && previous != device) {
            changed = cudaSetDevice(device) == cudaSuccess;
        }
    }
    ~DeviceScope() { if (changed) cudaSetDevice(previous); }
};
template<class T> struct Buffer {
    T* p = nullptr; std::size_t capacity = 0; int device = 0;
    Buffer() = default;
    ~Buffer() { if (p) { DeviceScope guard(device); cudaFree(p); } }
    Buffer(const Buffer&) = delete; Buffer& operator=(const Buffer&) = delete;
    void allocate(std::size_t n) {
        if (n <= capacity) return;
        if (n > std::numeric_limits<std::size_t>::max()/sizeof(T))
            throw std::overflow_error("device capacity overflow");
        T* replacement = nullptr;
        checked(cudaGetDevice(&device));
        checked(cudaMalloc(reinterpret_cast<void**>(&replacement),n*sizeof(T)));
        if (p) cudaFree(p);
        p = replacement; capacity = n;
    }
    std::uint64_t bytes() const { return capacity*sizeof(T); }
};
struct EventPhase {
    cudaEvent_t begin = nullptr, end = nullptr; cudaStream_t stream;
    explicit EventPhase(cudaStream_t s) : stream(s) {
        checked(cudaEventCreate(&begin));
        try { checked(cudaEventCreate(&end)); }
        catch (...) { cudaEventDestroy(begin); throw; }
    }
    ~EventPhase() { cudaEventDestroy(begin); cudaEventDestroy(end); }
    void start() { checked(cudaEventRecord(begin,stream)); }
    double finish() {
        checked(cudaEventRecord(end,stream)); checked(cudaEventSynchronize(end));
        float time = 0; checked(cudaEventElapsedTime(&time,begin,end)); return time;
    }
};
struct DeviceGrid { Id shape[3]; double lower[3], upper[3]; };
struct Aggregate {
    Id count = 0;
    double lower[3]{}, upper[3]{}, mean[3]{};
};
struct Combine {
    __host__ __device__ Aggregate operator()(const Aggregate& a, const Aggregate& b) const {
        if (!a.count) return b;
        if (!b.count) return a;
        Aggregate r; r.count = a.count+b.count;
        const double weight = static_cast<double>(b.count)/static_cast<double>(r.count);
        for (int axis=0;axis<3;++axis) {
            r.lower[axis] = a.lower[axis] < b.lower[axis] ? a.lower[axis] : b.lower[axis];
            r.upper[axis] = a.upper[axis] > b.upper[axis] ? a.upper[axis] : b.upper[axis];
            r.mean[axis] = a.mean[axis]+(b.mean[axis]-a.mean[axis])*weight;
        }
        return r;
    }
};
__global__ void classify_kernel(std::size_t n, const Counts* s, double alpha,
                                std::uint64_t minimum, std::uint8_t* mask) {
    const std::size_t b=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (b<n) mask[b] = s[b].total && s[b].total >= minimum &&
        static_cast<double>(s[b].high)/static_cast<double>(s[b].total) >= alpha;
}
__global__ void delta_flags(std::size_t n, const std::uint8_t* old_mask,
                            const std::uint8_t* mask, std::uint8_t* added, std::uint8_t* removed) {
    const std::size_t b=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (b<n) { added[b] = mask[b] && !old_mask[b]; removed[b] = old_mask[b] && !mask[b]; }
}
__device__ void touch(Id b, const Id* labels, Id* touched) {
    const Id root=labels[b]; if (root != background) atomicExch(touched+root,1u);
}
__global__ void mark_touched(std::size_t count, const Id* ids, bool activation,
                             DeviceGrid g, std::size_t n, const Id* labels, Id* touched) {
    const std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i>=count) return;
    const Id b=ids[i];
    if (!activation) { touch(b,labels,touched); return; }
    const std::size_t x=b%g.shape[0], y=(b/g.shape[0])%g.shape[1];
    const std::size_t plane=static_cast<std::size_t>(g.shape[0])*g.shape[1];
    if (x) touch(b-1,labels,touched);
    if (x+1<g.shape[0]) touch(b+1,labels,touched);
    if (y) touch(b-g.shape[0],labels,touched);
    if (y+1<g.shape[1]) touch(b+g.shape[0],labels,touched);
    if (b>=plane) touch(static_cast<Id>(b-plane),labels,touched);
    if (static_cast<std::size_t>(b)+plane<n) touch(static_cast<Id>(b+plane),labels,touched);
}
__global__ void repair_flags(std::size_t n, const std::uint8_t* old_mask,
                             const std::uint8_t* mask, const Id* labels,
                             const Id* touched, std::uint8_t* selected, bool full) {
    const std::size_t b=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (b<n) selected[b] = mask[b] && (full || !old_mask[b] ||
                                      (labels[b] != background && touched[labels[b]]));
}
__global__ void initialize_work(std::size_t count, const Id* ids, Id* parents) {
    const std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i<count) { const Id b=ids[i]; parents[b]=b; }
}
// Match B2's atomic path splitting; root IDs monotonically decrease.
__device__ Id root(Id* parents, Id b) {
    Id next=atomicAdd(parents+b,0u);
    while (next != b) {
        const Id grand=atomicAdd(parents+next,0u);
        atomicCAS(parents+b,next,grand); b=next; next=grand;
    }
    return b;
}
__device__ void unite(Id* parents, Id a, Id b) {
    for (;;) {
        a=root(parents,a); b=root(parents,b);
        if (a==b) return;
        if (a<b) { const Id tmp=a; a=b; b=tmp; }
        if (atomicCAS(parents+a,a,b)==a) return;
    }
}
__global__ void connect_work(std::size_t count, const Id* ids, DeviceGrid g,
                             const std::uint8_t* member, Id* parents) {
    const std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i>=count) return;
    const Id b=ids[i];
    const std::size_t plane=static_cast<std::size_t>(g.shape[0])*g.shape[1];
    if (b%g.shape[0] && member[b-1]) unite(parents,b,b-1);
    if ((b/g.shape[0])%g.shape[1] && member[b-g.shape[0]]) unite(parents,b,b-g.shape[0]);
    if (b>=plane && member[b-plane]) unite(parents,b,static_cast<Id>(b-plane));
}
__global__ void emit_labels(std::size_t count, const Id* ids, Id* parents,
                            Id* labels, Id* keys) {
    const std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i<count) { const Id b=ids[i]; const Id r=root(parents,b); labels[b]=r; keys[i]=r; }
}
__global__ void clear_deleted(std::size_t count, const Id* ids, Id* labels) {
    const std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i<count) labels[ids[i]]=background;
}
__device__ double edge(DeviceGrid g, int axis, Id i) {
    if (i==g.shape[axis]) return g.upper[axis];
    return g.lower[axis]+(g.upper[axis]-g.lower[axis])*
        (static_cast<double>(i)/static_cast<double>(g.shape[axis]));
}
__global__ void geometry(std::size_t count, DeviceGrid g, const Id* sorted_ids, Aggregate* values) {
    const std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i>=count) return;
    const Id b=sorted_ids[i];
    const std::size_t plane=static_cast<std::size_t>(g.shape[0])*g.shape[1];
    const Id xyz[3]{b%g.shape[0],(b/g.shape[0])%g.shape[1],static_cast<Id>(b/plane)};
    Aggregate a; a.count=1;
    for (int axis=0;axis<3;++axis) {
        a.lower[axis]=edge(g,axis,xyz[axis]); a.upper[axis]=edge(g,axis,xyz[axis]+1);
        a.mean[axis]=a.lower[axis]+(a.upper[axis]-a.lower[axis])*0.5;
    }
    values[i]=a;
}
void add_checked(std::uint64_t& a, std::uint64_t b) {
    if (b>std::numeric_limits<std::uint64_t>::max()-a) throw std::overflow_error("particle count overflow");
    a+=b;
}
} // namespace

struct IncrementalIndex::Impl {
    Grid grid; IncrementalPolicy policy; int device=0; cudaStream_t stream=nullptr;
    bool valid=false, allocated=false;
    DeviceGrid dg{};
    std::vector<Component> directory;
    Buffer<std::uint8_t> old_mask, next_mask, added_flag, deleted_flag, member, temporary;
    Buffer<Id> labels, parents, touched, added_ids, deleted_ids, work_ids, touched_ids;
    Buffer<Id> keys, sorted_keys, sorted_ids, unique, counters;
    Buffer<Aggregate> values, reduced;
    Buffer<Counts> stats_upload;
    std::size_t select_bytes=0, sort_bytes=0, reduce_bytes=0;
    explicit Impl(const Grid& g, IncrementalPolicy p) : grid(g), policy(p) {
        validate_policy(p);
        if (g.size()>background) throw std::invalid_argument("CUDA grid exceeds uint32 ID capacity");
        checked(cudaGetDevice(&device));
        const auto lo=g.lower(0), hi=g.upper(g.size()-1);
        for (int axis=0;axis<3;++axis) {
            dg.shape[axis]=static_cast<Id>(g.shape()[axis]); dg.lower[axis]=lo[axis]; dg.upper[axis]=hi[axis];
        }
        checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    }
    ~Impl() {
        DeviceScope guard(device);
        if (stream) { cudaStreamSynchronize(stream); cudaStreamDestroy(stream); }
    }
    void check_device() {
        int current=0; checked(cudaGetDevice(&current));
        if (current != device) throw std::invalid_argument("incremental engine used on different CUDA device");
    }
    void allocate() {
        if (allocated) return;
        const auto n=grid.size();
        old_mask.allocate(n); next_mask.allocate(n); labels.allocate(n);
        added_flag.allocate(n); deleted_flag.allocate(n); member.allocate(n);
        parents.allocate(n); touched.allocate(n); added_ids.allocate(n); deleted_ids.allocate(n);
        work_ids.allocate(n); touched_ids.allocate(n); keys.allocate(n); sorted_keys.allocate(n);
        sorted_ids.allocate(n); unique.allocate(n); counters.allocate(5);
        values.allocate(n); reduced.allocate(n); stats_upload.allocate(n);
        const thrust::counting_iterator<Id> ids(0);
        checked(cub::DeviceSelect::Flagged(nullptr,select_bytes,ids,member.p,work_ids.p,counters.p,n,stream));
        // Id flags for touched selection have the same dispatch/workspace as byte flags
        // on the current toolkit, but query both to avoid assuming that contract.
        std::size_t touched_bytes=0;
        checked(cub::DeviceSelect::Flagged(nullptr,touched_bytes,ids,touched.p,touched_ids.p,counters.p,n,stream));
        select_bytes=std::max(select_bytes,touched_bytes);
        checked(cub::DeviceRadixSort::SortPairs(nullptr,sort_bytes,keys.p,sorted_keys.p,work_ids.p,sorted_ids.p,n,0,32,stream));
        checked(cub::DeviceReduce::ReduceByKey(nullptr,reduce_bytes,sorted_keys.p,unique.p,values.p,reduced.p,
                                               counters.p,Combine{},n,stream));
        temporary.allocate(std::max({select_bytes,sort_bytes,reduce_bytes}));
        allocated=true;
    }
    template<class Flag> void select(Flag* flag, Id* output, Id* count) {
        std::size_t bytes=temporary.capacity;
        checked(cub::DeviceSelect::Flagged(temporary.p,bytes,thrust::counting_iterator<Id>(0),
                                           flag,output,count,grid.size(),stream));
    }
    void upload(void* dst, const void* src, std::size_t bytes, IncrementalTelemetry& t) {
        if (bytes) checked(cudaMemcpyAsync(dst,src,bytes,cudaMemcpyHostToDevice,stream));
        t.h2d_bytes+=bytes;
    }
    void download(void* dst, const void* src, std::size_t bytes, IncrementalTelemetry& t) {
        if (bytes) checked(cudaMemcpyAsync(dst,src,bytes,cudaMemcpyDeviceToHost,stream));
        t.d2h_bytes+=bytes;
        checked(cudaStreamSynchronize(stream));
    }
    void memory(IncrementalTelemetry& t) const {
        t.resident_bytes=old_mask.bytes()+next_mask.bytes()+labels.bytes();
        t.scratch_bytes=added_flag.bytes()+deleted_flag.bytes()+member.bytes()+temporary.bytes()+
            parents.bytes()+touched.bytes()+added_ids.bytes()+deleted_ids.bytes()+work_ids.bytes()+
            touched_ids.bytes()+keys.bytes()+sorted_keys.bytes()+sorted_ids.bytes()+unique.bytes()+
            counters.bytes()+values.bytes()+reduced.bytes()+stats_upload.bytes();
        t.peak_device_bytes=t.resident_bytes+t.scratch_bytes;
        t.host_directory_bytes=directory.capacity()*sizeof(Component);
    }
    Index run(const Mask* mask, const RoiConfig* config, const std::vector<Counts>* stats,
              std::uint64_t version, IncrementalTelemetry* telemetry) {
        const auto start=Clock::now();
        if (telemetry) *telemetry={};
        const auto n=grid.size();
        // All validation precedes device mutation and preserves the prior state.
        if (mask) {
            if (mask->size()!=n) throw std::invalid_argument("mask length must match grid");
            for (auto bit : *mask) if (bit>1) throw std::invalid_argument("mask must be binary");
        }
        if (config) config->validate();
        validate_counts(n,stats); check_device();
        IncrementalTelemetry t;
        t.mode=policy.mode; t.repair_fraction_threshold=policy.repair_fraction_threshold;
        t.initialized_before=valid;
        // Host validation is part of input_wall_ms and synchronized end-to-end time.
        t.input_wall_ms=elapsed(start,Clock::now());
        try {
            const auto allocation_start=Clock::now();
            allocate(); auto phase_owner=std::make_unique<EventPhase>(stream);
            auto& phase=*phase_owner;
            t.allocation_wall_ms=elapsed(allocation_start,Clock::now());
            const auto input_start=Clock::now();
            if (!valid) {
                checked(cudaMemsetAsync(old_mask.p,0,n,stream));
                checked(cudaMemsetAsync(labels.p,0xff,n*sizeof(Id),stream));
            }
            if (mask) upload(next_mask.p,mask->data(),n,t);
            if (config) {
                upload(stats_upload.p,stats->data(),n*sizeof(Counts),t);
                phase.start();
                classify_kernel<<<blocks(n),256,0,stream>>>(n,stats_upload.p,config->alpha,config->minimum_count,next_mask.p);
                launch_checked(); t.classification_gpu_ms=phase.finish();
            }
            checked(cudaStreamSynchronize(stream));
            t.input_wall_ms+=elapsed(input_start,Clock::now());
            const auto selection_start=Clock::now();
            phase.start();
            checked(cudaMemsetAsync(touched.p,0,n*sizeof(Id),stream));
            delta_flags<<<blocks(n),256,0,stream>>>(n,old_mask.p,next_mask.p,added_flag.p,deleted_flag.p);
            launch_checked();
            select(added_flag.p,added_ids.p,counters.p);
            select(deleted_flag.p,deleted_ids.p,counters.p+1);
            Id delta[2]{}; download(delta,counters.p,sizeof(delta),t);
            t.activations=delta[0]; t.deletions=delta[1];
            if (delta[0]) mark_touched<<<blocks(delta[0]),256,0,stream>>>(delta[0],added_ids.p,true,dg,n,labels.p,touched.p);
            if (delta[1]) mark_touched<<<blocks(delta[1]),256,0,stream>>>(delta[1],deleted_ids.p,false,dg,n,labels.p,touched.p);
            launch_checked();
            repair_flags<<<blocks(n),256,0,stream>>>(n,old_mask.p,next_mask.p,labels.p,touched.p,member.p,false);
            launch_checked(); select(member.p,work_ids.p,counters.p+2);
            select(touched.p,touched_ids.p,counters.p+3);
            Id selected[2]{}; download(selected,counters.p+2,sizeof(selected),t);
            t.repair_blocks=selected[0]; t.affected_old_components=selected[1];
            t.repair_fraction=static_cast<double>(t.repair_blocks)/static_cast<double>(n);
            t.selection_gpu_ms=phase.finish();
            std::vector<Id> affected(selected[1]);
            download(affected.data(),touched_ids.p,affected.size()*sizeof(Id),t);
            // Features are fixed before either candidate connectivity path executes.
            std::size_t cursor=0;
            for (const auto& c : directory) {
                while (cursor<affected.size() && affected[cursor]<c.label) ++cursor;
                if (cursor<affected.size() && affected[cursor]==c.label) {
                    t.affected_old_sizes.push_back(c.block_count); t.affected_old_blocks+=c.block_count;
                }
            }
            bool full=!valid || policy.mode==IncrementalMode::always_full ||
                (policy.mode==IncrementalMode::adaptive && t.repair_fraction>policy.repair_fraction_threshold);
            if (!valid) t.path=IncrementalPath::initial_full;
            else if (policy.mode==IncrementalMode::always_full) t.path=IncrementalPath::forced_full;
            else if (full) t.path=IncrementalPath::adaptive_full;
            else if (!delta[0] && !delta[1]) t.path=IncrementalPath::statistics_only;
            else t.path=IncrementalPath::repair;
            t.selection_wall_ms=elapsed(selection_start,Clock::now());
            phase.start();
            Id work=selected[0];
            if (full) {
                repair_flags<<<blocks(n),256,0,stream>>>(n,old_mask.p,next_mask.p,labels.p,touched.p,member.p,true);
                launch_checked(); select(member.p,work_ids.p,counters.p+4);
                download(&work,counters.p+4,sizeof(Id),t);
                checked(cudaMemsetAsync(labels.p,0xff,n*sizeof(Id),stream));
            } else if (delta[1]) {
                clear_deleted<<<blocks(delta[1]),256,0,stream>>>(delta[1],deleted_ids.p,labels.p); launch_checked();
            }
            t.connectivity_blocks=work;
            if (work) {
                initialize_work<<<blocks(work),256,0,stream>>>(work,work_ids.p,parents.p); launch_checked();
                connect_work<<<blocks(work),256,0,stream>>>(work,work_ids.p,dg,member.p,parents.p); launch_checked();
                emit_labels<<<blocks(work),256,0,stream>>>(work,work_ids.p,parents.p,labels.p,keys.p); launch_checked();
            }
            t.connectivity_gpu_ms=phase.finish();
            phase.start();
            Id run_count=0;
            if (work) {
                auto bytes=temporary.capacity;
                checked(cub::DeviceRadixSort::SortPairs(temporary.p,bytes,keys.p,sorted_keys.p,work_ids.p,sorted_ids.p,work,0,32,stream));
                geometry<<<blocks(work),256,0,stream>>>(work,dg,sorted_ids.p,values.p); launch_checked();
                bytes=temporary.capacity;
                checked(cub::DeviceReduce::ReduceByKey(temporary.p,bytes,sorted_keys.p,unique.p,values.p,reduced.p,
                                                       counters.p+4,Combine{},work,stream));
                download(&run_count,counters.p+4,sizeof(Id),t);
            }
            t.geometry_gpu_ms=phase.finish();
            const auto materialization_start=Clock::now();
            Index out{Mask(n),std::vector<BlockId>(n),{}};
            std::vector<Id> host_labels(n), roots(run_count);
            std::vector<Aggregate> aggregates(run_count);
            download(out.mask.data(),next_mask.p,n,t);
            download(host_labels.data(),labels.p,n*sizeof(Id),t);
            download(roots.data(),unique.p,roots.size()*sizeof(Id),t);
            download(aggregates.data(),reduced.p,aggregates.size()*sizeof(Aggregate),t);
            for (std::size_t b=0;b<n;++b) out.labels[b]=host_labels[b]==background ? inactive : host_labels[b];
            t.materialization_wall_ms=elapsed(materialization_start,Clock::now());
            const auto metadata_start=Clock::now();
            if (!full) {
                cursor=0;
                for (const auto& c : directory) {
                    while (cursor<affected.size() && affected[cursor]<c.label) ++cursor;
                    if (cursor==affected.size() || affected[cursor]!=c.label) out.components.push_back(c);
                }
            }
            t.reused_components=out.components.size(); t.repaired_components=run_count;
            for (std::size_t i=0;i<run_count;++i) {
                const auto& a=aggregates[i];
                Component c{roots[i],a.count,{},{},{},std::nullopt,Component::Status::rebuilt,version};
                for (int axis=0;axis<3;++axis) {
                    c.lower_m[axis]=a.lower[axis]; c.upper_m[axis]=a.upper[axis]; c.centroid_m[axis]=a.mean[axis];
                }
                out.components.push_back(c);
            }
            std::sort(out.components.begin(),out.components.end(),[](const Component& a,const Component& b){return a.label<b.label;});
            // No CPU connectivity: this dense lookup solely refreshes exact aggregate counts.
            std::vector<std::size_t> directory_slot;
            if (stats) directory_slot.assign(n,std::numeric_limits<std::size_t>::max());
            for (std::size_t i=0;i<out.components.size();++i) {
                auto& c=out.components[i]; c.snapshot_version=version;
                c.particles=stats ? std::optional<Counts>(Counts{}) : std::nullopt;
                if (stats) directory_slot[c.label]=i;
            }
            if (stats) for (std::size_t b=0;b<n;++b) if (host_labels[b]!=background) {
                auto& count=*out.components.at(directory_slot.at(host_labels[b])).particles;
                add_checked(count.total,(*stats)[b].total); add_checked(count.high,(*stats)[b].high);
            }
            // Commit only after all GPU work, host allocations, and overflow checks succeed.
            directory=out.components;
            std::swap(old_mask.p,next_mask.p); valid=true;
            t.host_metadata_wall_ms=elapsed(metadata_start,Clock::now());
            phase_owner.reset();
            memory(t); t.end_to_end_ms=elapsed(start,Clock::now());
            if (telemetry) *telemetry=std::move(t);
            return out;
        } catch (...) {
            // Ensure no queued work survives into the next call or frees active scratch.
            cudaStreamSynchronize(stream); valid=false; directory.clear();
            throw;
        }
    }
};
const char* incremental_path_name(IncrementalPath p) noexcept {
    switch (p) {
    case IncrementalPath::initial_full: return "initial_full";
    case IncrementalPath::forced_full: return "forced_full";
    case IncrementalPath::adaptive_full: return "adaptive_full";
    case IncrementalPath::repair: return "repair";
    case IncrementalPath::statistics_only: return "statistics_only";
    }
    return "unknown";
}
IncrementalIndex::IncrementalIndex(const Grid& g, IncrementalPolicy p) : impl_(std::make_unique<Impl>(g,p)) {}
IncrementalIndex::~IncrementalIndex() = default;
void IncrementalIndex::reset() noexcept { impl_->valid=false; impl_->directory.clear(); }
bool IncrementalIndex::initialized() const noexcept { return impl_->valid; }
void IncrementalIndex::set_policy(IncrementalPolicy p) { validate_policy(p); impl_->policy=p; }
Index IncrementalIndex::update_mask(const Mask& m, std::uint64_t v,
                                    const std::optional<std::vector<Counts>>& s, IncrementalTelemetry* t) {
    return impl_->run(&m,nullptr,s ? &*s : nullptr,v,t);
}
Index IncrementalIndex::update_summaries(const RoiConfig& c, const std::vector<Counts>& s,
                                         std::uint64_t v, IncrementalTelemetry* t) {
    return impl_->run(nullptr,&c,&s,v,t);
}
} // namespace roi::cuda
