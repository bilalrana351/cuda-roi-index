#include "roi/gpu_queries.hpp"
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <thrust/iterator/constant_iterator.h>
#include <algorithm>
#include <chrono>
#include <climits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace roi::cuda {
namespace {
using Clock=std::chrono::steady_clock;
using U=std::uint32_t;
using K=std::uint64_t;
constexpr U nil=UINT32_MAX;
double ms(Clock::time_point t) { return std::chrono::duration<double,std::milli>(Clock::now()-t).count(); }
void ck(cudaError_t e) { if(e!=cudaSuccess) throw std::runtime_error(std::string("CUDA query: ")+cudaGetErrorString(e)); }
void require(bool b,const char* s) { if(!b) throw std::invalid_argument(s); }
void cap(std::size_t used,std::size_t add,std::size_t limit) {
    if(used>limit || add>limit-used) throw std::overflow_error("GPU lineage capacity exceeded");
}
struct DeviceGuard {
    int old=0; bool change=false;
    explicit DeviceGuard(int d) { if(cudaGetDevice(&old)==cudaSuccess && old!=d) {change=true; cudaSetDevice(d);} }
    ~DeviceGuard() {if(change) cudaSetDevice(old);}
};
struct Stream {
    cudaStream_t s=nullptr; int device=0;
    Stream() {ck(cudaGetDevice(&device));ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));}
    ~Stream() {DeviceGuard guard(device); if(s) {cudaStreamSynchronize(s);cudaStreamDestroy(s);}}
    void check() const {int d=0;ck(cudaGetDevice(&d));require(d==device,"current CUDA device differs from prepared owner");}
    void sync() const {ck(cudaStreamSynchronize(s));}
};
template<class T> struct Buffer {
    T* p=nullptr; std::size_t n=0; int device=0;
    Buffer()=default;
    explicit Buffer(std::size_t size):n(size) {
        ck(cudaGetDevice(&device));
        if(n) {if(n>SIZE_MAX/sizeof(T)) throw std::overflow_error("device buffer overflow");ck(cudaMalloc(reinterpret_cast<void**>(&p),bytes()));}
    }
    Buffer(const Buffer&)=delete; Buffer& operator=(const Buffer&)=delete;
    Buffer(Buffer&& o) noexcept:p(o.p),n(o.n),device(o.device) {o.p=nullptr;o.n=0;}
    Buffer& operator=(Buffer&& o) noexcept {std::swap(p,o.p);std::swap(n,o.n);std::swap(device,o.device);return *this;}
    ~Buffer() {if(p) {DeviceGuard g(device);cudaFree(p);}}
    std::size_t bytes() const {return n*sizeof(T);}
};
struct Timer {
    cudaEvent_t a=nullptr,b=nullptr; cudaStream_t s;
    explicit Timer(cudaStream_t stream):s(stream) {ck(cudaEventCreate(&a));try {ck(cudaEventCreate(&b));ck(cudaEventRecord(a,s));}catch(...) {cudaEventDestroy(a);throw;}}
    double end() {ck(cudaEventRecord(b,s));ck(cudaEventSynchronize(b));float t=0;ck(cudaEventElapsedTime(&t,a,b));return t;}
    ~Timer() {cudaEventDestroy(a);cudaEventDestroy(b);}
};
template<class T> void upload(Buffer<T>& b,const T* p,std::size_t n,cudaStream_t s,QueryTelemetry& t) {
    if(n) {ck(cudaMemcpyAsync(b.p,p,n*sizeof(T),cudaMemcpyHostToDevice,s)); t.h2d_bytes+=n*sizeof(T);}
}
template<class T> void download(T* p,const Buffer<T>& b,std::size_t n,cudaStream_t s,QueryTelemetry& t) {
    if(n) {ck(cudaMemcpyAsync(p,b.p,n*sizeof(T),cudaMemcpyDeviceToHost,s));t.d2h_bytes+=n*sizeof(T);}
}
struct Dir {U label; double lo[3],hi[3];};
struct Window {double lo[3],hi[3];};
Window device_window(const QueryWindow& w) {Window x{};for(int a=0;a<3;++a) {x.lo[a]=w.lower_m[static_cast<std::size_t>(a)];x.hi[a]=w.upper_m[static_cast<std::size_t>(a)];}return x;}
struct Lattice {std::size_t nx,ny,nz; const double *x,*y,*z;};
struct Bounds {std::size_t x,y,z,nx,ny,nz;};
__device__ bool hit(const double* lo,const double* hi,Window w) {
    for(int a=0;a<3;++a) if(!(lo[a]<w.hi[a] && w.lo[a]<hi[a])) return false;
    return true;
}
__global__ void prune(const Dir* d,std::size_t n,Window w,unsigned char* flags,U* count) {
    const auto i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n && hit(d[i].lo,d[i].hi,w)) {flags[d[i].label]=1;atomicAdd(count,1u);}
}
__global__ void scan(const unsigned char* mask,const U* labels,Lattice g,Bounds b,Window w,
                     std::size_t n,bool components,const unsigned char* candidates,U* out) {
    const auto i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=n) return;
    const auto x=b.x+i%b.nx,y=b.y+(i/b.nx)%b.ny,z=b.z+i/(b.nx*b.ny);
    const auto id=x+g.nx*(y+g.ny*z);
    const double lo[3]={g.x[x],g.y[y],g.z[z]},hi[3]={g.x[x+1],g.y[y+1],g.z[z+1]};
    U value=nil;
    if(mask[id] && hit(lo,hi,w) && (!candidates || candidates[labels[id]]))
        value=components?labels[id]:static_cast<U>(id);
    out[i]=value;
}
struct SumU { __host__ __device__ U operator()(U a,U b) const {return a+b;} };
struct ValidU {__host__ __device__ bool operator()(U x) const {return x!=nil;}};
struct ValidK {__host__ __device__ bool operator()(K x) const {return x!=UINT64_MAX;}};
unsigned blocks(std::size_t n) {return static_cast<unsigned>((n+255)/256);}
std::size_t axis_bound(const std::vector<double>& e,double value,bool upper) {
    // Upper-edge <= window.lower for starts; lower-edge < window.upper for ends.
    const auto n=e.size()-1;
    std::size_t l=0,r=n;
    while(l<r) {auto m=l+(r-l)/2;bool before=upper?e[m]<value:e[m+1]<=value;if(before)l=m+1;else r=m;}
    return l;
}
std::size_t pos(const TrackedFrame& f,BlockId label) {
    auto it=std::lower_bound(f.components.begin(),f.components.end(),label,[](auto c,BlockId l){return c.label<l;});
    require(it!=f.components.end() && it->label==label,"unknown frame-local label");
    return static_cast<std::size_t>(it-f.components.begin());
}
struct PairSlots {U a,b;};
__global__ void overlap_keys(const U* a,const U* b,std::size_t n,K* out) {
    auto i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n) out[i]=(a[i]==nil || b[i]==nil)?UINT64_MAX:(static_cast<K>(a[i])<<32)|b[i];
}
__global__ void follow(const PairSlots* edges,std::size_t n,const U* from,U* to) {
    auto i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n && from[edges[i].a]) atomicExch(to+edges[i].b,1u);
}
__global__ void frontier_slots(const U* frontier,std::size_t n,U* slots) {
    auto i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n) slots[i]=frontier[i]?static_cast<U>(i):nil;
}
}
struct GpuQueryIndex::Impl {
    Grid grid;
    std::vector<Component> directory;
    std::vector<double> edges[3];
    Stream stream;
    Buffer<unsigned char> mask;
    Buffer<U> labels;
    Buffer<Dir> dirs;
    Buffer<double> xyz;
    std::size_t resident=0;
    Impl(const Grid& g,const Index& i,QueryTelemetry& t):grid(g),directory(i.components) {
        const auto v=Clock::now();
        if(g.size()>static_cast<std::size_t>(INT_MAX)) throw std::overflow_error("GPU query grid exceeds signed CUB/uint32 capacity");
        validate_query_index(g,i); t.validation_ms=ms(v);
        const auto u=Clock::now();
        mask=Buffer<unsigned char>(g.size());labels=Buffer<U>(g.size());dirs=Buffer<Dir>(directory.size());
        std::vector<U> host(g.size());for(std::size_t b=0;b<host.size();++b)host[b]=i.labels[b]==inactive?nil:static_cast<U>(i.labels[b]);
        std::vector<Dir> hd;hd.reserve(directory.size());
        for(const auto& c:directory) {Dir d{};d.label=static_cast<U>(c.label);for(int a=0;a<3;++a) {d.lo[a]=c.lower_m[static_cast<std::size_t>(a)];d.hi[a]=c.upper_m[static_cast<std::size_t>(a)];}hd.push_back(d);}
        std::vector<double> he;
        for(std::size_t a=0;a<3;++a) {
            auto& e=edges[a];e.reserve(g.shape()[a]+1);
            for(std::size_t j=0;j<g.shape()[a];++j) {std::array<std::size_t,3> c{0,0,0};c[a]=j;e.push_back(g.lower(g.id(c))[a]);}
            e.push_back(g.upper(g.size()-1)[a]); he.insert(he.end(),e.begin(),e.end());
        }
        xyz=Buffer<double>(he.size());
        upload(mask,i.mask.data(),i.mask.size(),stream.s,t);upload(labels,host.data(),host.size(),stream.s,t);
        upload(dirs,hd.data(),hd.size(),stream.s,t);upload(xyz,he.data(),he.size(),stream.s,t);stream.sync();
        resident=mask.bytes()+labels.bytes()+dirs.bytes()+xyz.bytes();
        t.upload_ms=ms(u);t.resident_bytes=resident;t.peak_device_bytes=resident;
    }
    Lattice lattice() const {return {grid.shape()[0],grid.shape()[1],grid.shape()[2],xyz.p,xyz.p+edges[0].size(),xyz.p+edges[0].size()+edges[1].size()};}
};
GpuQueryIndex::GpuQueryIndex(const Grid& g,const Index& i,QueryTelemetry* telemetry) {
    QueryTelemetry t;auto start=Clock::now();impl_=std::make_shared<Impl>(g,i,t);t.wall_ms=ms(start);if(telemetry)*telemetry=t;
}
GpuQueryIndex::~GpuQueryIndex()=default;
const Grid& GpuQueryIndex::grid() const {return impl_->grid;}
std::vector<BlockId> GpuQueryIndex::window(const QueryWindow& w,WindowScan mode,bool components,QueryTelemetry* telemetry) const {
    auto start=Clock::now();QueryTelemetry t;const auto& p=*impl_;p.stream.check();w.validate();
    require(mode==WindowScan::full || mode==WindowScan::subwindow || mode==WindowScan::directory,"invalid scan mode");
    require(mode!=WindowScan::directory || components,"directory scan returns components");
    Bounds b{0,0,0,p.grid.shape()[0],p.grid.shape()[1],p.grid.shape()[2]};
    if(mode!=WindowScan::full) {
        std::size_t lo[3],hi[3];for(std::size_t a=0;a<3;++a) {lo[a]=axis_bound(p.edges[a],w.lower_m[a],false);hi[a]=axis_bound(p.edges[a],w.upper_m[a],true);}
        b={lo[0],lo[1],lo[2],hi[0]-lo[0],hi[1]-lo[1],hi[2]-lo[2]};
    }
    const auto n=b.nx*b.ny*b.nz;t.examined_blocks=n;t.resident_bytes=p.resident;t.peak_device_bytes=p.resident;
    std::vector<BlockId> result;
    if(n) {
        Buffer<U> raw(n),selected(n),sorted(n),unique(n),counter(1),candidate_count(1);
        Buffer<unsigned char> flags(mode==WindowScan::directory?p.grid.size():0);
        std::size_t select_bytes=0,sort_bytes=0,unique_bytes=0;
        ck(cub::DeviceSelect::If(nullptr,select_bytes,raw.p,selected.p,counter.p,static_cast<int>(n),ValidU{},p.stream.s));
        ck(cub::DeviceRadixSort::SortKeys(nullptr,sort_bytes,selected.p,sorted.p,static_cast<int>(n),0,32,p.stream.s));
        ck(cub::DeviceSelect::Unique(nullptr,unique_bytes,sorted.p,unique.p,counter.p,static_cast<int>(n),p.stream.s));
        Buffer<unsigned char> temp(std::max({select_bytes,sort_bytes,unique_bytes}));
        t.scratch_bytes=raw.bytes()+selected.bytes()+sorted.bytes()+unique.bytes()+counter.bytes()+candidate_count.bytes()+flags.bytes()+temp.bytes();
        t.peak_device_bytes+=t.scratch_bytes;
        Timer timer(p.stream.s);
        if(flags.n) {
            t.directory_entries=p.directory.size();ck(cudaMemsetAsync(flags.p,0,flags.bytes(),p.stream.s));ck(cudaMemsetAsync(candidate_count.p,0,sizeof(U),p.stream.s));
            if(p.dirs.n) prune<<<blocks(p.dirs.n),256,0,p.stream.s>>>(p.dirs.p,p.dirs.n,device_window(w),flags.p,candidate_count.p);
        }
        scan<<<blocks(n),256,0,p.stream.s>>>(p.mask.p,p.labels.p,p.lattice(),b,device_window(w),n,components,flags.p,raw.p);ck(cudaGetLastError());
        ck(cub::DeviceSelect::If(temp.p,select_bytes,raw.p,selected.p,counter.p,static_cast<int>(n),ValidU{},p.stream.s));
        U count=0;download(&count,counter,1,p.stream.s,t);p.stream.sync();
        if(count) {
            ck(cub::DeviceRadixSort::SortKeys(temp.p,sort_bytes,selected.p,sorted.p,static_cast<int>(count),0,32,p.stream.s));
            ck(cub::DeviceSelect::Unique(temp.p,unique_bytes,sorted.p,unique.p,counter.p,static_cast<int>(count),p.stream.s));
            download(&count,counter,1,p.stream.s,t);p.stream.sync();
        }
        t.gpu_ms=timer.end();auto materialize=Clock::now();
        std::vector<U> host(count);download(host.data(),unique,count,p.stream.s,t);
        U nc=0;if(flags.n)download(&nc,candidate_count,1,p.stream.s,t);p.stream.sync();t.candidate_components=nc;
        result.assign(host.begin(),host.end());t.materialize_ms=ms(materialize);
    }
    t.result_count=result.size();t.wall_ms=ms(start);if(telemetry)*telemetry=t;return result;
}
namespace {
struct CountedPair {K key; U count;};
std::vector<CountedPair> overlaps(const U* old,const U* next,std::size_t n,const Stream& stream,QueryTelemetry& t) {
    const auto start=Clock::now();
    std::vector<CountedPair> result;
    {
    Buffer<K> raw(n),selected(n),sorted(n),keys(n);Buffer<U> counts(n),counter(1);
    std::size_t a=0,b=0,c=0;
    auto ones=thrust::make_constant_iterator<U>(1);
    ck(cub::DeviceSelect::If(nullptr,a,raw.p,selected.p,counter.p,static_cast<int>(n),ValidK{},stream.s));
    ck(cub::DeviceRadixSort::SortKeys(nullptr,b,selected.p,sorted.p,static_cast<int>(n),0,64,stream.s));
    ck(cub::DeviceReduce::ReduceByKey(nullptr,c,sorted.p,keys.p,ones,counts.p,counter.p,SumU{},static_cast<int>(n),stream.s));
    Buffer<unsigned char> temp(std::max({a,b,c}));
    t.scratch_bytes=raw.bytes()+selected.bytes()+sorted.bytes()+keys.bytes()+counts.bytes()+counter.bytes()+temp.bytes();
    Timer timer(stream.s);
    overlap_keys<<<blocks(n),256,0,stream.s>>>(old,next,n,raw.p);ck(cudaGetLastError());
    ck(cub::DeviceSelect::If(temp.p,a,raw.p,selected.p,counter.p,static_cast<int>(n),ValidK{},stream.s));
    U count=0;download(&count,counter,1,stream.s,t);stream.sync();
    if(count) {
        ck(cub::DeviceRadixSort::SortKeys(temp.p,b,selected.p,sorted.p,static_cast<int>(count),0,64,stream.s));
        ck(cub::DeviceReduce::ReduceByKey(temp.p,c,sorted.p,keys.p,ones,counts.p,counter.p,SumU{},static_cast<int>(count),stream.s));
        download(&count,counter,1,stream.s,t);stream.sync();
    }
    t.gpu_ms=timer.end();auto m=Clock::now();
    std::vector<K> hk(count);std::vector<U> hc(count);download(hk.data(),keys,count,stream.s,t);download(hc.data(),counts,count,stream.s,t);stream.sync();
    result.reserve(count);for(std::size_t i=0;i<count;++i)result.push_back({hk[i],hc[i]});
    t.materialize_ms=ms(m);
    }
    t.overlap_ms=ms(start);t.examined_blocks=n;return result;
}
}
struct GpuLineageTracker::Impl {
    std::shared_ptr<GpuQueryIndex::Impl> previous;
    Stream stream;
    TrackingLimits limits;
    PersistentId last=0;std::size_t nodes=0,edges=0,graph_bytes=0;
    std::vector<TrackedFrame> frames;
    std::vector<TrackingTransition> transitions;
    std::vector<Buffer<PairSlots>> graph;
    Impl(const GpuQueryIndex& p,TrackingLimits lim):previous(p.impl_),limits(lim) {}
    void stamp(const GpuQueryIndex::Impl& p,FrameStamp s) const {
        p.stream.check();stream.check();require(p.stream.device==previous->stream.device,"frame device changed");
        const auto& a=p.grid;const auto& b=previous->grid;
        require(a.shape()==b.shape() && a.lower(0)==b.lower(0) && a.upper(a.size()-1)==b.upper(b.size()-1),"tracking grid changed");
        for(const auto& c:p.directory)require(c.snapshot_version==s.snapshot_version,"frame/directory version mismatch");
    }
    void ids(std::size_t fresh) const {if(last>limits.max_id || fresh>limits.max_id-last)throw std::overflow_error("GPU lineage ID exhausted");}
};
GpuLineageTracker::GpuLineageTracker(const GpuQueryIndex& p,FrameStamp s,TrackingLimits limits,QueryTelemetry* telemetry) {
    const auto start=Clock::now();QueryTelemetry t;
    impl_=std::make_unique<Impl>(p,limits);auto& h=*impl_;h.stamp(*p.impl_,s);
    cap(0,1,limits.max_frames);cap(0,p.impl_->directory.size(),limits.max_nodes);h.ids(p.impl_->directory.size());
    TrackedFrame f{s,{}};for(const auto& c:p.impl_->directory)f.components.push_back({c.label,++h.last});
    h.nodes=f.components.size();h.frames.push_back(std::move(f));t.host_assembly_ms=ms(start);
    t.resident_bytes=p.impl_->resident;t.peak_device_bytes=t.resident_bytes;t.wall_ms=ms(start);if(telemetry)*telemetry=t;
}
GpuLineageTracker::~GpuLineageTracker()=default;
const std::vector<TrackedFrame>& GpuLineageTracker::frames() const {return impl_->frames;}
const std::vector<TrackingTransition>& GpuLineageTracker::transitions() const {return impl_->transitions;}
const TrackingTransition& GpuLineageTracker::advance(const GpuQueryIndex& p,FrameStamp s,QueryTelemetry* telemetry) {
    const auto start=Clock::now();QueryTelemetry t;auto& h=*impl_;h.stamp(*p.impl_,s);
    require(s.timestep>h.frames.back().stamp.timestep,"tracking timestep must increase");
    cap(h.frames.size(),1,h.limits.max_frames);cap(h.nodes,p.impl_->directory.size(),h.limits.max_nodes);
    auto pairs=overlaps(h.previous->labels.p,p.impl_->labels.p,p.grid().size(),h.stream,t);
    cap(h.edges,pairs.size(),h.limits.max_edges);
    const auto assembly=Clock::now();const auto& old=h.frames.back();TrackedFrame next{s,{}};
    for(const auto& c:p.impl_->directory)next.components.push_back({c.label,0});
    const auto na=old.components.size(),nb=next.components.size();cap(na,nb,SIZE_MAX);
    std::vector<std::size_t> od(na),nd(nb),sole(nb),parent(na+nb),ga(na+nb),gb(na+nb);
    std::iota(parent.begin(),parent.end(),0);
    auto root=[&](std::size_t a) {while(parent[a]!=a) {parent[a]=parent[parent[a]];a=parent[a];}return a;};
    std::vector<PairSlots> slots;slots.reserve(pairs.size());
    for(const auto& pair:pairs) {
        auto a=pos(old,static_cast<U>(pair.key>>32)),b=pos(next,static_cast<U>(pair.key));
        ++od[a];++nd[b];sole[b]=a;parent[root(a)]=root(na+b);slots.push_back({static_cast<U>(a),static_cast<U>(b)});
    }
    for(std::size_t a=0;a<na;++a)++ga[root(a)];for(std::size_t b=0;b<nb;++b)++gb[root(na+b)];
    std::size_t fresh=0;for(std::size_t b=0;b<nb;++b)if(!(nd[b]==1 && od[sole[b]]==1))++fresh;h.ids(fresh);auto last=h.last;
    for(std::size_t b=0;b<nb;++b)next.components[b].id=nd[b]==1 && od[sole[b]]==1?old.components[sole[b]].id:++last;
    TrackingTransition tr{old.stamp,s,{},{},{}};
    for(std::size_t a=0;a<na;++a)tr.previous_events.push_back({old.components[a].label,old.components[a].id,od[a]?TrackingEvent::none:TrackingEvent::disappearance});
    for(std::size_t b=0;b<nb;++b)tr.current_events.push_back({next.components[b].label,next.components[b].id,nd[b]?TrackingEvent::none:TrackingEvent::creation});
    for(std::size_t i=0;i<pairs.size();++i) {
        auto a=slots[i].a,b=slots[i].b;auto flags=TrackingEvent::none;
        if(od[a]==1 && nd[b]==1)flags=flags|TrackingEvent::persistence;
        if(od[a]>1)flags=flags|TrackingEvent::split;if(nd[b]>1)flags=flags|TrackingEvent::merge;
        if(ga[root(a)]>1 && gb[root(a)]>1)flags=flags|TrackingEvent::many_to_many;
        tr.edges.push_back({old.components[a].label,next.components[b].label,old.components[a].id,next.components[b].id,pairs[i].count,flags});
        tr.previous_events[a].flags=tr.previous_events[a].flags|flags;tr.current_events[b].flags=tr.current_events[b].flags|flags;
    }
    // All allocations and graph upload complete before logical state publication.
    h.frames.reserve(h.frames.size()+1);h.transitions.reserve(h.transitions.size()+1);h.graph.reserve(h.graph.size()+1);
    t.host_assembly_ms=ms(assembly);
    auto u=Clock::now();Buffer<PairSlots> device_edges(slots.size());upload(device_edges,slots.data(),slots.size(),h.stream.s,t);h.stream.sync();t.upload_ms=ms(u);
    t.resident_bytes=h.graph_bytes+h.previous->resident+(h.previous==p.impl_?0:p.impl_->resident);
    t.peak_device_bytes=t.resident_bytes+std::max(t.scratch_bytes,device_edges.bytes());
    h.graph_bytes+=device_edges.bytes();h.graph.push_back(std::move(device_edges));h.frames.push_back(std::move(next));h.transitions.push_back(std::move(tr));
    h.previous=p.impl_;h.last=last;h.nodes+=nb;h.edges+=pairs.size();
    t.result_count=pairs.size();t.wall_ms=ms(start);if(telemetry)*telemetry=t;return h.transitions.back();
}
std::vector<TrackedComponent> GpuLineageTracker::successors(FrameNode source,std::size_t target,QueryTelemetry* telemetry) const {
    const auto start=Clock::now();QueryTelemetry t;auto& h=*impl_;h.stream.check();
    require(source.frame<h.frames.size() && target<h.frames.size() && source.frame<=target,"invalid lineage frame range");
    const auto source_slot=pos(h.frames[source.frame],source.label);
    std::size_t maxnodes=0;for(auto f=source.frame;f<=target;++f)maxnodes=std::max(maxnodes,h.frames[f].components.size());
    std::vector<TrackedComponent> out;
    {
    Buffer<U> a(maxnodes),b(maxnodes),raw(maxnodes),selected(maxnodes),counter(1);
    std::size_t temp_bytes=0;ck(cub::DeviceSelect::If(nullptr,temp_bytes,raw.p,selected.p,counter.p,static_cast<int>(maxnodes),ValidU{},h.stream.s));Buffer<unsigned char> temp(temp_bytes);
    t.resident_bytes=h.graph_bytes+h.previous->resident;t.scratch_bytes=a.bytes()+b.bytes()+raw.bytes()+selected.bytes()+counter.bytes()+temp.bytes();t.peak_device_bytes=t.resident_bytes+t.scratch_bytes;
    Timer timer(h.stream.s);ck(cudaMemsetAsync(a.p,0,a.bytes(),h.stream.s));
    U one=1;ck(cudaMemcpyAsync(a.p+source_slot,&one,sizeof(one),cudaMemcpyHostToDevice,h.stream.s));t.h2d_bytes+=sizeof(one);
    for(auto f=source.frame;f<target;++f) {
        ck(cudaMemsetAsync(b.p,0,b.bytes(),h.stream.s));const auto& edges=h.graph[f];
        if(edges.n)follow<<<blocks(edges.n),256,0,h.stream.s>>>(edges.p,edges.n,a.p,b.p);
        t.examined_blocks+=edges.n;std::swap(a,b);
    }
    const auto n=h.frames[target].components.size();U count=0;
    if(n) {
        frontier_slots<<<blocks(n),256,0,h.stream.s>>>(a.p,n,raw.p);ck(cudaGetLastError());
        ck(cub::DeviceSelect::If(temp.p,temp_bytes,raw.p,selected.p,counter.p,static_cast<int>(n),ValidU{},h.stream.s));
        download(&count,counter,1,h.stream.s,t);
    }
    t.gpu_ms=timer.end();auto m=Clock::now();std::vector<U> slots(count);download(slots.data(),selected,count,h.stream.s,t);h.stream.sync();
    out.reserve(count);for(auto slot:slots)out.push_back(h.frames[target].components[slot]);
    t.materialize_ms=ms(m);
    }
    t.result_count=out.size();t.wall_ms=ms(start);if(telemetry)*telemetry=t;return out;
}
} // namespace roi::cuda
