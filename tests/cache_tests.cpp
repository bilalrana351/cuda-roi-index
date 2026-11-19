#include "roi/cache.hpp"
#include "roi/fixtures.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

namespace {
using namespace roi;
using namespace roi::cuda;
std::size_t checks=0,cases=0;
void check(bool b,const char* s,int line) {
    ++checks; if (!b) throw std::runtime_error(std::string("line ")+std::to_string(line)+": "+s);
}
#define CHECK(...) check((__VA_ARGS__),#__VA_ARGS__,__LINE__)
template<class E=std::invalid_argument,class F> void rejects(F f) {
    bool caught=false; try { f(); } catch (const E&) { caught=true; } CHECK(caught);
}
void same(const Grid& g,const Index& a,const Index& b) {
    ++cases; CHECK(a.mask==b.mask); CHECK(a.labels==b.labels); CHECK(a.components.size()==b.components.size());
    const auto lo=g.lower(0),hi=g.upper(g.size()-1);
    for (std::size_t i=0;i<a.components.size();++i) {
        const auto& x=a.components[i]; const auto& y=b.components[i];
        CHECK(x.label==y.label); CHECK(x.block_count==y.block_count); CHECK(x.snapshot_version==y.snapshot_version);
        CHECK(x.status==y.status); CHECK(x.particles.has_value()==y.particles.has_value());
        if (x.particles) { CHECK(x.particles->total==y.particles->total); CHECK(x.particles->high==y.particles->high); }
        for (std::size_t k=0;k<3;++k) {
            const auto scale=std::max({hi[k]-lo[k],std::abs(lo[k]),std::abs(hi[k])});
            for (const auto& pair: {std::pair<double,double>{x.lower_m[k],y.lower_m[k]},
                {x.upper_m[k],y.upper_m[k]},{x.centroid_m[k],y.centroid_m[k]}}) {
                CHECK(std::isfinite(pair.first)); CHECK(std::isfinite(pair.second));
                CHECK(std::abs(pair.first-pair.second)<=1e-18+2e-11*scale);
            }
        }
    }
}
CacheConfig cfg(const Grid& g,CachePolicy p,std::array<std::size_t,3> shape,std::size_t slots=1,std::uint64_t decay=16) {
    CacheConfig c{shape,UINT64_MAX,p,decay}; const auto full=CacheIndex::layout(g,c);
    c.budget_bytes=full.page_bytes*slots+full.control_bytes; return c;
}
void accounting(CacheIndex& x,const CacheTelemetry& t,const CacheConfig& c) {
    const auto m=x.memory(); CHECK(m.payload_bytes+m.control_bytes<=c.budget_bytes);
    CHECK(m.payload_bytes==m.slot_count*m.page_bytes);
    CHECK(m.logical_payload_bytes==m.page_count*m.page_bytes);
    CHECK(m.page_bytes==m.page_cells*m.record_bytes);
    CHECK(m.scratch_bytes==m.page_cells*(m.record_bytes+sizeof(unsigned int)));
    CHECK(m.peak_device_bytes==m.payload_bytes+m.control_bytes+m.scratch_bytes);
    CHECK(t.references==t.hits+t.misses); CHECK(t.references==t.acquisitions_checked);
    CHECK(t.peak_persistent_bytes<=c.budget_bytes);
    CHECK(t.avoided_payload_h2d_bytes<=t.hits*m.page_bytes);
    CHECK(t.memory.peak_device_bytes==m.peak_device_bytes);
    std::size_t resident=0;
    for (std::size_t p=0;p<m.page_count;++p) {
        const auto state=x.page_state(p); resident+=state.resident;
        CHECK(!state.pinned); CHECK(state.host_version<=state.version);
        CHECK(state.dirty || state.host_version==state.version);
        CHECK(!state.dirty || state.resident);
    }
    CHECK(resident<=m.slot_count);
}
void emit(const char* name,CachePolicy p,const CacheTelemetry& t) {
    const auto& m=t.memory;
    std::cout<<"{\"case\":\""<<name<<"\",\"policy\":\""<<cache_policy_name(p)
      <<"\",\"correct\":true,\"references\":"<<t.references<<",\"hits\":"<<t.hits<<",\"misses\":"<<t.misses
      <<",\"evictions\":"<<t.evictions<<",\"dirty_writebacks\":"<<t.dirty_writebacks
      <<",\"h2d_bytes\":"<<t.h2d_bytes<<",\"d2h_bytes\":"<<t.d2h_bytes
      <<",\"avoided_payload_h2d_bytes\":"<<t.avoided_payload_h2d_bytes<<",\"changed_pages\":"<<t.changed_pages
      <<",\"recomputed_pages\":"<<t.recomputed_pages<<",\"reused_topology_pages\":"<<t.reused_topology_pages<<",\"logical_payload_bytes\":"<<m.logical_payload_bytes
      <<",\"slots\":"<<m.slot_count<<",\"payload_bytes\":"<<m.payload_bytes<<",\"control_bytes\":"<<m.control_bytes
      <<",\"scratch_bytes\":"<<m.scratch_bytes<<",\"peak_device_bytes\":"<<m.peak_device_bytes
      <<",\"host_backing_bytes\":"<<m.host_backing_bytes<<",\"host_control_bytes\":"<<m.host_control_bytes
      <<",\"host_page_staging_bytes\":"<<m.host_page_staging_bytes<<",\"host_output_bytes\":"<<t.host_output_bytes
      <<",\"host_stitch_scratch_bytes\":"<<t.host_stitch_scratch_bytes<<",\"host_input_scratch_bytes\":"<<t.host_input_scratch_bytes
      <<",\"total_ms\":"<<t.total_ms<<",\"host_scan_ms\":"<<t.host_scan_ms<<",\"host_schedule_ms\":"<<t.host_schedule_ms
      <<",\"transfer_wall_ms\":"<<t.transfer_wall_ms<<",\"local_gpu_ms\":"<<t.local_gpu_ms
      <<",\"host_stitch_ms\":"<<t.host_stitch_ms<<",\"host_metadata_ms\":"<<t.host_metadata_ms
      <<",\"materialization_ms\":"<<t.materialization_ms<<"}\n";
}
void update(CacheIndex& x,const Grid& g,const CacheConfig& c,const Mask& m,std::uint64_t v,
            const std::optional<std::vector<Counts>>& stats=std::nullopt) {
    CacheTelemetry t; same(g,x.update_mask(m,v,stats,&t),roi::rebuild_mask(g,m,v,stats)); accounting(x,t,c);
}
void fixtures(CachePolicy p) {
    for (const auto& seq:topology_fixtures()) {
        const auto c=cfg(seq.grid,p,{2,2,2}); CacheIndex x(seq.grid,c);
        for (const auto& frame:seq.frames) update(x,seq.grid,c,frame.mask,cases);
    }
    const Grid g({33,9,3},{-4e-6,-2e-6,10e-6},{4e-6,6e-6,12e-6});
    const auto c=cfg(g,p,{4,3,2}); CacheIndex x(g,c); Mask m(g.size(),0);
    // A one-slot component spanning 9 pages: delete an internal and cross-page bridge.
    for (std::size_t a=0;a<33;++a) m[g.id({a,0,0})]=1;
    for (const std::size_t cut: {2u,3u,4u,0u,32u}) {
        update(x,g,c,m,cases); const auto b=g.id({cut,0,0}); m[b]=0; update(x,g,c,m,cases); m[b]=1;
    }
    // Alternate paths cross both page faces; removing one route does not split.
    for (std::size_t a=0;a<33;++a) m[g.id({a,1,0})]=1;
    update(x,g,c,m,cases); m[g.id({4,0,0})]=0; update(x,g,c,m,cases);
    m[g.id({4,1,0})]=0; update(x,g,c,m,cases);
    std::fill(m.begin(),m.end(),1); update(x,g,c,m,cases);
    // Empty a whole page and remove the canonical minimum.
    for (std::size_t z=0;z<2;++z) for (std::size_t y=0;y<3;++y) for (std::size_t a=0;a<4;++a) m[g.id({a,y,z})]=0;
    update(x,g,c,m,cases);
    CacheTelemetry t; const auto before=x.page_state(1);
    same(g,x.update_mask(m,718,std::nullopt,&t),roi::rebuild_mask(g,m,718)); accounting(x,t,c);
    CHECK(t.changed_pages==0 && t.recomputed_pages==0 && t.references==0);
    CHECK(x.page_state(1).version==before.version); CHECK(x.page_state(1).topology_version==before.topology_version);
}
void sequential(CachePolicy p) {
    const Grid g({11,7,5},{-3e-6,-2e-6,-1e-6},{4e-6,5e-6,6e-6}); std::mt19937 rng(0xB4CA4Eu);
    for (const std::size_t capacity: {1u,3u}) {
        const auto c=cfg(g,p,{4,3,2},capacity,7); CacheIndex x(g,c); Mask m(g.size()); std::vector<Counts> s(g.size());
        for (int frame=0;frame<24;++frame) {
            for (BlockId b=0;b<g.size();++b) {
                if (!frame || rng()%11==0) m[b]=static_cast<std::uint8_t>(rng()%100<45);
                s[b]={rng()%1000,0}; s[b].high=rng()%(s[b].total+1);
            }
            if (frame%3==0) update(x,g,c,m,static_cast<std::uint64_t>(frame));
            else update(x,g,c,m,static_cast<std::uint64_t>(frame),s);
        }
        CacheTelemetry t;
        const RoiConfig rc{0,0.5,4}; same(g,x.update_summaries(rc,s,829,&t),roi::rebuild_summaries(g,rc,s,829)); accounting(x,t,c);
    }
}
void pages(CachePolicy p) {
    const Grid g({12,1,1},{0,0,0},{12e-6,1e-6,1e-6}); const auto c=cfg(g,p,{4,1,1}); CacheIndex x(g,c);
    Mask mask(g.size(),1); std::vector<Counts> stats(g.size(),{2,1}); update(x,g,c,mask,1,stats);
    CacheTelemetry t; const auto old=x.page_state(0);
    auto s=std::vector<Counts>(4,{3,2}); x.write_page(0,Mask(4,1),s,&t); accounting(x,t,c);
    CHECK(t.recomputed_pages==0); CHECK(x.page_state(0).topology_version==old.topology_version);
    CHECK(x.page_state(0).version==old.version+1); CHECK(x.page_state(0).dirty);
    CHECK(x.page_state(0).host_version==old.version);
    CHECK(t.h2d_bytes==2*x.memory().page_bytes); // miss: old payload consumed + current input.
    auto second=Mask(4,1); second[0]=0;
    x.write_page(1,second,std::vector<Counts>(4,{4,2}),&t); accounting(x,t,c);
    CHECK(t.evictions==1 && t.dirty_writebacks==1); CHECK(x.page_state(0).host_version==old.version+1);
    CHECK(t.h2d_bytes==x.memory().page_bytes); // topology replacement: no old reload.
    CHECK(t.avoided_payload_h2d_bytes==0); CHECK(t.recomputed_pages==1);
    emit("forced_dirty_eviction",p,t);
    for (std::size_t b=0;b<4;++b) stats[b]={3,2};
    for (std::size_t b=4;b<8;++b) stats[b]={4,2};
    mask[4]=0;
    // Force topology-bearing dirty eviction too, before materialization can flush it.
    x.read_page(0,&t); accounting(x,t,c); CHECK(t.dirty_writebacks==1 && t.evictions==1);
    auto recovered=x.read_page(1,&t); accounting(x,t,c);
    CHECK(recovered.mask==second); CHECK(recovered.labels==std::vector<BlockId>({inactive,5,5,5}));
    CHECK(recovered.statistics->at(1).total==4); CHECK(!recovered.state.dirty);
    CHECK(recovered.state.version==recovered.state.host_version);
    same(g,x.materialize(9,&t),roi::rebuild_mask(g,mask,9,stats)); accounting(x,t,c);
    CHECK(t.dirty_writebacks==0);
    auto page=x.read_page(0,&t); accounting(x,t,c); CHECK(t.misses==1);
    CHECK(page.mask==Mask(4,1)); CHECK(page.labels==std::vector<BlockId>(4,0));
    CHECK(page.statistics->at(0).total==3); CHECK(page.state.host_version==page.state.version);
    page=x.read_page(0,&t); accounting(x,t,c); CHECK(t.hits==1 && t.h2d_bytes==0);
    CHECK(t.avoided_payload_h2d_bytes==x.memory().page_bytes); CHECK(t.d2h_bytes==x.memory().page_bytes);
    x.write_page(0,Mask(4,1),std::vector<Counts>(4,{5,3}),&t); accounting(x,t,c);
    CHECK(t.hits==1); CHECK(t.avoided_payload_h2d_bytes==x.memory().page_bytes);
    CHECK(t.h2d_bytes==x.memory().page_bytes); CHECK(t.recomputed_pages==0);
    const auto version=x.page_state(0).version;
    x.write_page(0,Mask(4,1),std::vector<Counts>(4,{5,3}),&t); accounting(x,t,c);
    CHECK(t.changed_pages==0 && t.references==0); CHECK(x.page_state(0).version==version);
    x.flush(&t); accounting(x,t,c); CHECK(t.dirty_writebacks==0); // no-op comparison flushed first.
    for (std::size_t b=0;b<4;++b) stats[b]={5,3};
    same(g,x.materialize(10,&t),roi::rebuild_mask(g,mask,10,stats)); accounting(x,t,c);
    emit("post_dirty_materialize",p,t);
    // Missing/present zero statistics still versions payload meaning; topology reused.
    const auto v=x.page_state(0).version,top=x.page_state(0).topology_version;
    update(x,g,c,mask,11); CHECK(x.page_state(0).version==v+1); CHECK(x.page_state(0).topology_version==top);
    const auto absent=x.page_state(0).version;
    update(x,g,c,mask,12,std::vector<Counts>(g.size())); CHECK(x.page_state(0).version==absent+1);
    CHECK(x.page_state(0).topology_version==top);
    update(x,g,c,mask,13,std::vector<Counts>(g.size())); CHECK(x.page_state(0).version==absent+1);
}
void full_residency(CachePolicy p) {
    const Grid g({7,5,3},{-2e-6,-1e-6,0},{3e-6,4e-6,5e-6});
    auto c=cfg(g,p,{3,2,2}); c.budget_bytes=CacheIndex::layout(g,c).logical_payload_bytes;
    CacheIndex x(g,c); Mask m(g.size(),1); std::vector<Counts> s(g.size(),{2,1});
    update(x,g,c,m,1,s); CacheTelemetry t;
    for (auto& count:s) count={4,3};
    same(g,x.update_mask(m,2,s,&t),roi::rebuild_mask(g,m,2,s)); accounting(x,t,c);
    CHECK(t.references==x.memory().page_count && t.hits==t.references && t.misses==0);
    CHECK(t.recomputed_pages==0); CHECK(t.h2d_bytes==x.memory().logical_payload_bytes);
    CHECK(t.avoided_payload_h2d_bytes==x.memory().logical_payload_bytes);
    CHECK(t.d2h_bytes==x.memory().logical_payload_bytes); // current payload flushed for CPU output.
    emit("full_residency_statistics_only",p,t);
    // Subset access-order changes preserve the complete index under both policies.
    for (std::size_t k=0;k<x.memory().page_count;++k) {
        const auto page=x.memory().page_count-1-k; auto r=x.read_page(page,&t); accounting(x,t,c);
        const auto origin=x.page_origin(page); const auto ps=c.page_shape;
        for (std::size_t i=0;i<r.mask.size();++i) {
            const std::array<std::size_t,3> xyz{origin[0]+i%ps[0],origin[1]+(i/ps[0])%ps[1],origin[2]+i/(ps[0]*ps[1])};
            bool inside=true; for (std::size_t a=0;a<3;++a) inside=inside && xyz[a]<g.shape()[a];
            CHECK(r.mask[i]==inside);
            if (!inside) { CHECK(r.labels[i]==inactive); CHECK(r.statistics->at(i).total==0); }
        }
    }
    same(g,x.materialize(3),roi::rebuild_mask(g,m,3,s));
}
void policies() {
    const Grid g({4,1,1},{0,0,0},{4,1,1});
    for (const auto p:{CachePolicy::lru,CachePolicy::decayed_activity}) {
        const auto c=cfg(g,p,{1,1,1},2,1000); CacheIndex x(g,c); update(x,g,c,Mask(4,1),0);
        for (const std::size_t page:{0u,0u,0u,1u,2u}) {
            CacheTelemetry t; const auto r=x.read_page(page,&t); CHECK(r.labels.at(0)==page); accounting(x,t,c);
        }
        CHECK(x.page_state(2).resident);
        CHECK(x.page_state(p==CachePolicy::lru ? 1:0).resident);
        CHECK(!x.page_state(p==CachePolicy::lru ? 0:1).resident);
    }
    // Identical decaying traces produce identical decisions, without future knowledge.
    const auto c=cfg(g,CachePolicy::decayed_activity,{1,1,1},2,2); CacheIndex a(g,c),b(g,c);
    update(a,g,c,Mask(4,1),0); update(b,g,c,Mask(4,1),0);
    for (const std::size_t page:{0u,0u,1u,2u,0u,3u,3u,2u,1u}) {
        CacheTelemetry ta,tb; a.read_page(page,&ta); b.read_page(page,&tb); accounting(a,ta,c); accounting(b,tb,c);
        CHECK(ta.hits==tb.hits && ta.evictions==tb.evictions);
        for (std::size_t i=0;i<4;++i) CHECK(a.page_state(i).resident==b.page_state(i).resident);
        same(g,a.materialize(17),roi::rebuild_mask(g,Mask(4,1),17));
    }
}
void invalid_and_overflow(CachePolicy p) {
    const Grid g({5,3,2},{0,0,0},{5,3,2}); auto c=cfg(g,p,{2,2,2});
    auto bad=c; --bad.budget_bytes; rejects([&]{CacheIndex::layout(g,bad);}); rejects([&]{CacheIndex x(g,bad);});
    bad=c; bad.page_shape[0]=0; rejects([&]{CacheIndex::layout(g,bad);});
    bad=c; bad.decay_interval=0; rejects([&]{CacheIndex::layout(g,bad);});
    bad=c; bad.page_shape={UINT64_MAX,UINT64_MAX,2}; rejects<std::overflow_error>([&]{CacheIndex::layout(g,bad);});
    bad=c; bad.policy=static_cast<CachePolicy>(99); rejects([&]{CacheIndex::layout(g,bad);});
    CacheIndex x(g,c); rejects([&]{x.read_page(0);}); rejects([&]{x.materialize();});
    Mask m(g.size(),1); update(x,g,c,m,4); const auto before=x.page_state(0).version;
    rejects([&]{x.update_mask({1});}); rejects([&]{x.update_mask(Mask(g.size(),2));});
    rejects([&]{x.update_mask(m,0,std::vector<Counts>(g.size(),{1,2}));});
    rejects([&]{x.update_summaries({0,NAN,1},std::vector<Counts>(g.size()));});
    rejects([&]{x.update_mask(m,0,std::vector<Counts>(g.size(),{max_block_count+1,0}));});
    rejects([&]{x.write_page(0,Mask(8,1),std::vector<Counts>(8));});
    rejects([&]{x.write_page(0,Mask(1));});
    rejects([&]{x.read_page(x.memory().page_count);});
    rejects([&]{x.write_page(x.memory().page_count-1,Mask(8,1));});
    CHECK(x.page_state(0).version==before); same(g,x.materialize(4),roi::rebuild_mask(g,m,4));
    const Grid line({2048,1,1},{0,0,0},{2048e-6,1e-6,1e-6});
    const auto lc=cfg(line,p,{64,1,1}); CacheIndex y(line,lc);
    std::vector<Counts> counts(line.size(),{max_block_count,max_block_count}); Mask all(line.size(),1);
    rejects<std::overflow_error>([&]{y.update_mask(all,0,counts);}); CHECK(!y.initialized());
    --counts.back().total; --counts.back().high; update(y,line,lc,all,1,counts);
    auto partial=all; partial[1024]=0; counts.back()={max_block_count,max_block_count}; update(y,line,lc,partial,2,counts);
    update(y,line,lc,Mask(line.size(),0),3,counts); // inactive counts never cause global false rejection.
    CacheTelemetry t; const RoiConfig off{0,1,1}; auto zero=std::vector<Counts>(line.size(),{max_block_count,0});
    same(line,y.update_summaries(off,zero,4,&t),roi::rebuild_summaries(line,off,zero,4)); accounting(y,t,lc);
    // Every finite summaries path, including all-on, must check component uint64 overflow.
    rejects<std::overflow_error>([&]{y.update_summaries({0,0,1},counts,5);});
    update(y,line,lc,all,6); // mutation failure recovery.
    const Grid extreme({4,3,2},{-8e307,-2e307,1e307},{8e307,2e307,3e307});
    const auto ec=cfg(extreme,p,{2,2,2}); CacheIndex e(extreme,ec); update(e,extreme,ec,Mask(24,1),7);
}
void small() {
    for (const auto p:{CachePolicy::lru,CachePolicy::decayed_activity}) {
        fixtures(p); sequential(p); pages(p); full_residency(p); invalid_and_overflow(p);
    }
    policies();
}
void smoke() {
    const Grid g({128,128,128},{-40e-6,-30e-6,0},{40e-6,30e-6,120e-6});
    for (const auto p:{CachePolicy::lru,CachePolicy::decayed_activity}) {
        auto c=cfg(g,p,{8,8,8}); c.budget_bytes=CacheIndex::layout(g,c).logical_payload_bytes/20;
        CacheIndex x(g,c); Mask m(g.size(),1); CacheTelemetry t;
        same(g,x.update_mask(m,1,std::nullopt,&t),roi::rebuild_mask(g,m,1)); accounting(x,t,c);
        CHECK(x.memory().payload_bytes<=x.memory().logical_payload_bytes/20);
        CHECK(t.evictions>0); emit("128cubed_full_5percent",p,t);
        // Delete a whole plane: both remaining components still exceed the budget.
        for (std::size_t z=0;z<128;++z) for (std::size_t y=0;y<128;++y) m[g.id({64,y,z})]=0;
        same(g,x.update_mask(m,2,std::nullopt,&t),roi::rebuild_mask(g,m,2)); accounting(x,t,c);
        CHECK(t.recomputed_pages==256); emit("128cubed_split_5percent",p,t);
        const auto v=x.page_state(0).version;
        same(g,x.update_mask(m,3,std::nullopt,&t),roi::rebuild_mask(g,m,3)); accounting(x,t,c);
        CHECK(t.recomputed_pages==0 && t.changed_pages==0 && t.h2d_bytes==0 && t.d2h_bytes==0);
        CHECK(x.page_state(0).version==v); emit("128cubed_unchanged_5percent",p,t);
    }
}
} // namespace
int main(int argc,char** argv) {
    try {
        const std::string mode=argc>1 ? argv[1]:"--all";
        if (mode=="--small" || mode=="--all") small();
        if (mode=="--smoke" || mode=="--all") smoke();
        if (mode!="--small" && mode!="--smoke" && mode!="--all") throw std::invalid_argument("use --small/--smoke/--all");
        std::cout<<"{\"result\":\"pass\",\"mode\":\""<<mode<<"\",\"cases\":"<<cases<<",\"checks\":"<<checks<<"}\n";
        return 0;
    } catch (const std::exception& e) { std::cerr<<"cache test failure: "<<e.what()<<'\n'; return 1; }
}
