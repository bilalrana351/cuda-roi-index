#include "roi/cache.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>

namespace roi::cuda {
namespace {
using Clock=std::chrono::steady_clock;
using Id=unsigned int;
constexpr Id bg=~Id{0};
struct Record { BlockId label=inactive; Counts counts{}; std::uint8_t mask=0; };
static_assert(sizeof(BlockId)==8, "cache requires 64-bit host/device BlockId");
std::uint64_t plus(std::uint64_t a,std::uint64_t b) {
    if (b>UINT64_MAX-a) throw std::overflow_error("cache uint64 addition overflow");
    return a+b;
}
std::uint64_t times(std::uint64_t a,std::uint64_t b) {
    if (b && a>UINT64_MAX/b) throw std::overflow_error("cache byte/count multiplication overflow");
    return a*b;
}
void add(std::uint64_t& a,std::uint64_t b) { a=plus(a,b); }
double elapsed(Clock::time_point a) { return std::chrono::duration<double,std::milli>(Clock::now()-a).count(); }
void require(bool b,const char* s) { if (!b) throw std::invalid_argument(s); }
void ck(cudaError_t e) { if (e!=cudaSuccess) throw std::runtime_error(std::string("CUDA cache: ")+cudaGetErrorString(e)); }
void counts_valid(const std::vector<Counts>& s,std::size_t n) {
    require(s.size()==n,"statistics length mismatch");
    for (auto c:s) require(c.high<=c.total && c.total<=max_block_count,"invalid per-block counts");
}
struct PageMeta {
    std::uint64_t version=0, host_version=0, topology_version=0, score=0, last=0;
    std::size_t slot=inactive;
};
struct Slot { std::size_t page=inactive; bool dirty=false, pinned=false; };
struct Shape { std::size_t p[3], origin[3], grid[3]; };
__device__ Id root(Id* p,Id b) {
    Id n=atomicAdd(p+b,0u);
    while (n!=b) { Id g=atomicAdd(p+n,0u); atomicCAS(p+b,n,g); b=n; n=g; }
    return b;
}
__device__ void unite(Id* p,Id a,Id b) {
    for (;;) { a=root(p,a); b=root(p,b); if (a==b) return;
        if (a<b) { Id t=a; a=b; b=t; } if (atomicCAS(p+a,a,b)==a) return; }
}
__global__ void apply(std::size_t n,Record* r,const Record* in,Id* parents,bool topology) {
    const auto b=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (b>=n) return;
    r[b].mask=in[b].mask; r[b].counts=in[b].counts;
    if (topology) { r[b].label=inactive; parents[b]=in[b].mask ? static_cast<Id>(b):bg; }
}
__global__ void connect(std::size_t n,Shape s,const Record* r,Id* p) {
    const auto b=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (b>=n || !r[b].mask) return;
    if (b%s.p[0] && r[b-1].mask) unite(p,static_cast<Id>(b),static_cast<Id>(b-1));
    if ((b/s.p[0])%s.p[1] && r[b-s.p[0]].mask) unite(p,static_cast<Id>(b),static_cast<Id>(b-s.p[0]));
    const auto plane=s.p[0]*s.p[1];
    if (b>=plane && r[b-plane].mask) unite(p,static_cast<Id>(b),static_cast<Id>(b-plane));
}
__global__ void emit(std::size_t n,Shape s,Record* r,Id* p) {
    const auto b=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (b>=n || !r[b].mask) return;
    const auto v=root(p,static_cast<Id>(b));
    r[b].label=s.origin[0]+v%s.p[0]+s.grid[0]*(s.origin[1]+(v/s.p[0])%s.p[1]+
                   s.grid[1]*(s.origin[2]+v/(s.p[0]*s.p[1])));
}
} // namespace
const char* cache_policy_name(CachePolicy p) noexcept { return p==CachePolicy::lru ? "lru":"decayed_activity"; }
CacheLayout CacheIndex::layout(const Grid& g,CacheConfig c) {
    require(c.policy==CachePolicy::lru || c.policy==CachePolicy::decayed_activity,"invalid cache policy");
    require(c.decay_interval>0,"zero decay interval");
    CacheLayout m; m.page_count=1; m.page_cells=1;
    for (std::size_t a=0;a<3;++a) {
        require(c.page_shape[a]>0,"zero page dimension");
        m.page_cells=times(m.page_cells,c.page_shape[a]);
        m.page_count=times(m.page_count,1+(g.shape()[a]-1)/c.page_shape[a]);
    }
    require(m.page_cells<=bg,"page exceeds uint32 local ID capacity");
    m.record_bytes=sizeof(Record); m.page_bytes=times(m.page_cells,sizeof(Record));
    m.logical_payload_bytes=times(m.page_count,m.page_bytes);
    // All mapping/version/policy state is host-only. No device control tables.
    m.control_bytes=0;
    m.slot_count=std::min<std::uint64_t>(m.page_count,c.budget_bytes/m.page_bytes);
    require(m.slot_count>0,"cache budget cannot fit one payload slot plus control");
    m.payload_bytes=times(m.slot_count,m.page_bytes);
    m.scratch_bytes=times(m.page_cells,sizeof(Record)+sizeof(Id));
    m.peak_device_bytes=plus(plus(m.payload_bytes,m.control_bytes),m.scratch_bytes);
    m.host_backing_bytes=m.logical_payload_bytes; m.host_page_staging_bytes=m.page_bytes;
    m.host_control_bytes=plus(times(m.page_count,sizeof(PageMeta)),times(m.slot_count,sizeof(Slot)));
    return m;
}
struct CacheIndex::Impl {
    Grid grid; CacheConfig config; CacheLayout mem;
    std::array<std::size_t,3> pages{};
    std::vector<Record> backing, input;
    std::vector<PageMeta> meta;
    std::vector<Slot> slots;
    Record *device=nullptr,*upload=nullptr; Id* parents=nullptr;
    cudaStream_t stream=nullptr; cudaEvent_t begin=nullptr,end=nullptr;
    int device_id=0; bool valid=false, has_stats=false;
    std::uint64_t request=0;
    Impl(const Grid& g,CacheConfig c):grid(g),config(c),mem(CacheIndex::layout(g,c)),
        backing(mem.page_count*mem.page_cells),input(mem.page_cells),meta(mem.page_count),slots(mem.slot_count) {
        for (std::size_t a=0;a<3;++a) pages[a]=1+(g.shape()[a]-1)/c.page_shape[a];
        mem.host_backing_bytes=times(backing.capacity(),sizeof(Record));
        mem.host_page_staging_bytes=times(input.capacity(),sizeof(Record));
        mem.host_control_bytes=plus(times(meta.capacity(),sizeof(PageMeta)),times(slots.capacity(),sizeof(Slot)));
        try {
            ck(cudaGetDevice(&device_id)); ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
            ck(cudaEventCreate(&begin)); ck(cudaEventCreate(&end));
            ck(cudaMalloc(reinterpret_cast<void**>(&device),mem.payload_bytes));
            ck(cudaMalloc(reinterpret_cast<void**>(&upload),mem.page_bytes));
            ck(cudaMalloc(reinterpret_cast<void**>(&parents),times(mem.page_cells,sizeof(Id))));
        } catch (...) { release(); throw; }
    }
    void release() noexcept {
        int old=0; cudaGetDevice(&old); cudaSetDevice(device_id);
        if (stream) cudaStreamSynchronize(stream);
        if (device) cudaFree(device); if (upload) cudaFree(upload); if (parents) cudaFree(parents);
        if (begin) cudaEventDestroy(begin); if (end) cudaEventDestroy(end);
        if (stream) cudaStreamDestroy(stream); cudaSetDevice(old);
    }
    ~Impl() { release(); }
    void check() const { int d=0; ck(cudaGetDevice(&d)); require(d==device_id,"cache used on another device"); }
    void need_valid() const { require(valid,"cache not initialized; call update_mask"); check(); }
    void page_check(std::size_t p) const { require(p<mem.page_count,"page ID out of range"); }
    std::array<std::size_t,3> origin(std::size_t p) const {
        page_check(p);
        return {p%pages[0]*config.page_shape[0],(p/pages[0])%pages[1]*config.page_shape[1],
                p/(pages[0]*pages[1])*config.page_shape[2]};
    }
    bool global(std::size_t p,std::size_t i,BlockId& b) const {
        auto xyz=origin(p);
        xyz[0]+=i%config.page_shape[0]; xyz[1]+=(i/config.page_shape[0])%config.page_shape[1];
        xyz[2]+=i/(config.page_shape[0]*config.page_shape[1]);
        for (std::size_t a=0;a<3;++a) if (xyz[a]>=grid.shape()[a]) return false;
        b=grid.id(xyz); return true;
    }
    std::size_t offset(BlockId b) const {
        auto xyz=grid.coordinates(b); std::size_t p[3],i[3];
        for (std::size_t a=0;a<3;++a) { p[a]=xyz[a]/config.page_shape[a]; i[a]=xyz[a]%config.page_shape[a]; }
        return (p[0]+pages[0]*(p[1]+pages[1]*p[2]))*mem.page_cells+
               i[0]+config.page_shape[0]*(i[1]+config.page_shape[1]*i[2]);
    }
    void clear() noexcept {
        if (stream) cudaStreamSynchronize(stream);
        valid=false; request=0;
        std::fill(meta.begin(),meta.end(),PageMeta{}); std::fill(slots.begin(),slots.end(),Slot{});
        std::fill(backing.begin(),backing.end(),Record{});
    }
    void finish(CacheTelemetry& t,Clock::time_point start,CacheTelemetry* out) const {
        t.memory=mem;
        t.peak_persistent_bytes=std::max(t.peak_persistent_bytes,plus(mem.payload_bytes,mem.control_bytes));
        t.total_ms=elapsed(start); if (out) *out=t;
    }
    void copy(void* dst,const void* src,std::uint64_t n,cudaMemcpyKind kind,CacheTelemetry& t) {
        auto start=Clock::now(); ck(cudaMemcpyAsync(dst,src,n,kind,stream)); ck(cudaStreamSynchronize(stream));
        add(kind==cudaMemcpyHostToDevice ? t.h2d_bytes:t.d2h_bytes,n); t.transfer_wall_ms+=elapsed(start);
    }
    void writeback(std::size_t s,CacheTelemetry& t) {
        auto& slot=slots[s]; if (!slot.dirty) return;
        require(!slot.pinned,"attempt to flush pinned slot");
        copy(backing.data()+slot.page*mem.page_cells,device+s*mem.page_cells,mem.page_bytes,cudaMemcpyDeviceToHost,t);
        meta[slot.page].host_version=meta[slot.page].version; slot.dirty=false; add(t.dirty_writebacks,1);
    }
    void flush_all(CacheTelemetry& t) { for (std::size_t s=0;s<slots.size();++s) writeback(s,t); }
    std::size_t acquire(std::size_t p,bool consume,CacheTelemetry& t) {
        auto start=Clock::now(); const auto transfer_before=t.transfer_wall_ms;
        page_check(p); add(request,1); add(t.references,1);
        if (config.policy==CachePolicy::decayed_activity && request%config.decay_interval==0)
            for (auto& m:meta) m.score/=2;
        auto& m=meta[p]; m.last=request; if (m.score!=UINT64_MAX) ++m.score;
        std::size_t s=m.slot;
        if (s!=inactive) {
            add(t.hits,1); if (consume) add(t.avoided_payload_h2d_bytes,mem.page_bytes);
        } else {
            add(t.misses,1); s=inactive;
            for (std::size_t j=0;j<slots.size();++j) if (slots[j].page==inactive) { s=j; break; }
            if (s==inactive) {
                for (std::size_t j=0;j<slots.size();++j) if (!slots[j].pinned) {
                    if (s==inactive) { s=j; continue; }
                    const auto a=slots[j].page,b=slots[s].page;
                    const auto& x=meta[a]; const auto& y=meta[b];
                    bool earlier=config.policy==CachePolicy::lru ? x.last<y.last :
                        (x.score<y.score || (x.score==y.score && x.last<y.last));
                    if (earlier || (x.last==y.last && x.score==y.score && a<b)) s=j;
                }
                require(s!=inactive,"all slots pinned");
                writeback(s,t); meta[slots[s].page].slot=inactive; add(t.evictions,1);
            }
            slots[s]={p,false,false}; m.slot=s;
            if (consume) copy(device+s*mem.page_cells,backing.data()+p*mem.page_cells,mem.page_bytes,cudaMemcpyHostToDevice,t);
        }
        require(!slots[s].pinned,"double pin"); slots[s].pinned=true;
        // Checked for every request, including hits. No allocations during acquisition.
        const auto persistent=plus(mem.payload_bytes,mem.control_bytes);
        if (persistent>config.budget_bytes) throw std::logic_error("cache budget exceeded");
        add(t.acquisitions_checked,1); t.peak_persistent_bytes=std::max(t.peak_persistent_bytes,persistent);
        t.host_schedule_ms+=std::max(0.0,elapsed(start)-(t.transfer_wall_ms-transfer_before));
        return s;
    }
    void write(std::size_t p,bool force,bool presence_change,CacheTelemetry& t) {
        if (meta[p].slot!=inactive) writeback(meta[p].slot,t); // Compare authoritative current payload.
        auto start=Clock::now();
        bool topology=force, changed=force || presence_change;
        for (std::size_t i=0;i<mem.page_cells;++i) {
            const auto& a=input[i]; const auto& b=backing[p*mem.page_cells+i];
            topology=topology || a.mask!=b.mask;
            changed=changed || a.mask!=b.mask || a.counts.total!=b.counts.total || a.counts.high!=b.counts.high;
        }
        t.host_scan_ms+=elapsed(start);
        if (!changed) { add(t.reused_topology_pages,1); return; }
        const auto next=plus(meta[p].version,1);
        const auto top=topology ? plus(meta[p].topology_version,1):meta[p].topology_version;
        const auto s=acquire(p,!topology,t);
        try {
            copy(upload,input.data(),mem.page_bytes,cudaMemcpyHostToDevice,t);
            Shape shape{}; const auto o=origin(p);
            for (std::size_t a=0;a<3;++a) { shape.p[a]=config.page_shape[a]; shape.origin[a]=o[a]; shape.grid[a]=grid.shape()[a]; }
            const auto blocks=static_cast<unsigned>((mem.page_cells+255)/256);
            ck(cudaEventRecord(begin,stream));
            apply<<<blocks,256,0,stream>>>(mem.page_cells,device+s*mem.page_cells,upload,parents,topology); ck(cudaGetLastError());
            if (topology) {
                connect<<<blocks,256,0,stream>>>(mem.page_cells,shape,device+s*mem.page_cells,parents); ck(cudaGetLastError());
                emit<<<blocks,256,0,stream>>>(mem.page_cells,shape,device+s*mem.page_cells,parents); ck(cudaGetLastError());
            }
            ck(cudaEventRecord(end,stream)); ck(cudaEventSynchronize(end));
            float dt=0; ck(cudaEventElapsedTime(&dt,begin,end)); t.local_gpu_ms+=dt;
            meta[p].version=next; meta[p].topology_version=top; slots[s].dirty=true; slots[s].pinned=false;
            add(t.changed_pages,1); add(topology ? t.recomputed_pages:t.reused_topology_pages,1);
        } catch (...) { slots[s].pinned=false; throw; }
    }
    Index run(const Mask&,std::uint64_t,const std::vector<Counts>*,CacheTelemetry*);
    Index assemble(std::uint64_t version,CacheTelemetry& t) {
        auto start=Clock::now(); const auto transfer_before=t.transfer_wall_ms;
        flush_all(t); t.materialization_ms+=std::max(0.0,elapsed(start)-(t.transfer_wall_ms-transfer_before));
        start=Clock::now();
        // Dense HOST union table only; fresh each materialization removes obsolete edges.
        std::vector<BlockId> uf(grid.size(),inactive);
        for (BlockId b=0;b<grid.size();++b) { const auto& r=backing[offset(b)]; if (r.mask) uf[r.label]=r.label; }
        auto root_host=[&](BlockId b) { while (uf[b]!=b) { uf[b]=uf[uf[b]]; b=uf[b]; } return b; };
        for (BlockId b=0;b<grid.size();++b) {
            const auto& r=backing[offset(b)]; if (!r.mask) continue;
            const auto xyz=grid.coordinates(b);
            for (std::size_t a=0;a<3;++a) if (xyz[a] && xyz[a]%config.page_shape[a]==0) {
                auto q=xyz; --q[a]; const auto& n=backing[offset(grid.id(q))]; if (!n.mask) continue;
                auto x=root_host(r.label),y=root_host(n.label); if (x!=y) uf[std::max(x,y)]=std::min(x,y);
            }
        }
        t.host_stitch_ms+=elapsed(start); start=Clock::now();
        Index out{Mask(grid.size()),std::vector<BlockId>(grid.size(),inactive),{}};
        std::vector<std::size_t> directory(grid.size(),inactive);
        for (BlockId b=0;b<grid.size();++b) {
            const auto& r=backing[offset(b)]; out.mask[b]=r.mask;
            if (r.mask) { out.labels[b]=root_host(r.label); directory[out.labels[b]]=0; }
        }
        t.materialization_ms+=elapsed(start); start=Clock::now();
        for (BlockId b=0;b<grid.size();++b) if (directory[b]!=inactive) {
            directory[b]=out.components.size();
            out.components.push_back(Component{b,0,grid.lower(b),grid.upper(b),{0,0,0},
                has_stats ? std::optional<Counts>(Counts{}):std::nullopt,Component::Status::rebuilt,version});
        }
        for (BlockId b=0;b<grid.size();++b) if (out.mask[b]) {
            auto& c=out.components[directory[out.labels[b]]]; ++c.block_count;
            const auto lo=grid.lower(b),hi=grid.upper(b),center=grid.center(b);
            for (std::size_t a=0;a<3;++a) {
                c.lower_m[a]=std::min(c.lower_m[a],lo[a]); c.upper_m[a]=std::max(c.upper_m[a],hi[a]);
                c.centroid_m[a]+=(center[a]-c.centroid_m[a])/static_cast<double>(c.block_count);
            }
            if (has_stats) { const auto counts=backing[offset(b)].counts;
                add(c.particles->total,counts.total); add(c.particles->high,counts.high); }
        }
        t.host_metadata_ms+=elapsed(start);
        t.host_output_bytes=plus(times(out.mask.capacity(),sizeof(std::uint8_t)),
            plus(times(out.labels.capacity(),sizeof(BlockId)),times(out.components.capacity(),sizeof(Component))));
        t.host_stitch_scratch_bytes=plus(times(uf.capacity(),sizeof(BlockId)),times(directory.capacity(),sizeof(std::size_t)));
        return out;
    }
};
CacheIndex::CacheIndex(const Grid& g,CacheConfig c):impl_(std::make_unique<Impl>(g,c)) {}
CacheIndex::~CacheIndex()=default;
CacheLayout CacheIndex::memory() const { return impl_->mem; }
bool CacheIndex::initialized() const noexcept { return impl_->valid; }
std::array<std::size_t,3> CacheIndex::page_origin(std::size_t p) const { return impl_->origin(p); }
CachePageState CacheIndex::page_state(std::size_t p) const {
    impl_->page_check(p); const auto& m=impl_->meta[p];
    bool resident=m.slot!=inactive;
    return {m.version,m.host_version,m.topology_version,resident,resident && impl_->slots[m.slot].dirty,
        resident && impl_->slots[m.slot].pinned};
}
Index CacheIndex::Impl::run(const Mask& mask,std::uint64_t v,const std::vector<Counts>* stats,CacheTelemetry* out) {
    auto start=Clock::now(); CacheTelemetry t; auto& x=*this;
    require(mask.size()==x.grid.size(),"mask length mismatch");
    for (auto bit:mask) require(bit<=1,"mask must be binary"); if (stats) counts_valid(*stats,x.grid.size()); x.check();
    t.host_scan_ms=elapsed(start);
    try {
        x.flush_all(t); const bool initial=!x.valid; if (initial) x.clear();
        for (std::size_t p=0;p<x.mem.page_count;++p) {
            auto pack=Clock::now();
            for (std::size_t i=0;i<x.mem.page_cells;++i) {
                BlockId b=0; auto& r=x.input[i]; r=Record{};
                if (x.global(p,i,b)) { r.mask=mask[b]; if (stats) r.counts=(*stats)[b]; }
            }
            t.host_scan_ms+=elapsed(pack); x.write(p,initial,(stats!=nullptr)!=x.has_stats,t);
        }
        x.has_stats=stats!=nullptr; x.valid=true;
        auto result=x.assemble(v,t); x.finish(t,start,out); return result;
    } catch (...) { x.clear(); throw; }
}
Index CacheIndex::update_mask(const Mask& mask,std::uint64_t v,const std::optional<std::vector<Counts>>& stats,CacheTelemetry* out) {
    return impl_->run(mask,v,stats ? &*stats:nullptr,out);
}
Index CacheIndex::update_summaries(const RoiConfig& c,const std::vector<Counts>& stats,std::uint64_t v,CacheTelemetry* out) {
    auto start=Clock::now(); auto mask=roi::classify(impl_->grid,c,stats);
    const auto classify_ms=elapsed(start);
    CacheTelemetry t; auto result=impl_->run(mask,v,&stats,&t); t.host_scan_ms+=classify_ms;
    t.host_input_scratch_bytes=times(mask.capacity(),sizeof(std::uint8_t)); t.total_ms=elapsed(start);
    if (out) *out=t; return result;
}
void CacheIndex::write_page(std::size_t p,const Mask& mask,const std::optional<std::vector<Counts>>& stats,CacheTelemetry* out) {
    auto start=Clock::now(); CacheTelemetry t; auto& x=*impl_; x.need_valid(); x.page_check(p);
    require(mask.size()==x.mem.page_cells,"padded page mask length mismatch");
    require(stats.has_value()==x.has_stats,"page statistics presence must match engine");
    if (stats) counts_valid(*stats,x.mem.page_cells);
    for (std::size_t i=0;i<mask.size();++i) {
        require(mask[i]<=1,"mask must be binary"); BlockId b=0;
        if (!x.global(p,i,b)) require(!mask[i] && (!stats || (!(*stats)[i].total && !(*stats)[i].high)),"nonzero padding");
    }
    for (std::size_t i=0;i<mask.size();++i) { x.input[i]=Record{}; x.input[i].mask=mask[i]; if (stats) x.input[i].counts=(*stats)[i]; }
    t.host_scan_ms=elapsed(start);
    try { x.write(p,false,false,t); x.finish(t,start,out); } catch (...) { x.clear(); throw; }
}
CachePage CacheIndex::read_page(std::size_t p,CacheTelemetry* out) {
    auto start=Clock::now(); CacheTelemetry t; auto& x=*impl_; x.need_valid(); x.page_check(p);
    try {
        const auto s=x.acquire(p,true,t);
        x.copy(x.input.data(),x.device+s*x.mem.page_cells,x.mem.page_bytes,cudaMemcpyDeviceToHost,t);
        x.slots[s].pinned=false;
        CachePage page{Mask(x.mem.page_cells),std::vector<BlockId>(x.mem.page_cells),std::nullopt,{}};
        if (x.has_stats) page.statistics=std::vector<Counts>(x.mem.page_cells);
        for (std::size_t i=0;i<x.mem.page_cells;++i) {
            page.mask[i]=x.input[i].mask; page.labels[i]=x.input[i].label;
            if (page.statistics) (*page.statistics)[i]=x.input[i].counts;
        }
        page.state=page_state(p); t.host_output_bytes=plus(times(page.mask.capacity(),sizeof(std::uint8_t)),
            plus(times(page.labels.capacity(),sizeof(BlockId)),page.statistics ? times(page.statistics->capacity(),sizeof(Counts)):0));
        x.finish(t,start,out); return page;
    } catch (...) { x.clear(); throw; }
}
void CacheIndex::flush(CacheTelemetry* out) {
    auto start=Clock::now(); CacheTelemetry t; auto& x=*impl_; x.need_valid();
    try { x.flush_all(t); x.finish(t,start,out); } catch (...) { x.clear(); throw; }
}
Index CacheIndex::materialize(std::uint64_t v,CacheTelemetry* out) {
    auto start=Clock::now(); CacheTelemetry t; auto& x=*impl_; x.need_valid();
    try { auto result=x.assemble(v,t); x.finish(t,start,out); return result; } catch (...) { x.clear(); throw; }
}
} // namespace roi::cuda
