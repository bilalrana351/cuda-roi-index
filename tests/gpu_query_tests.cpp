#include "roi/gpu_queries.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

namespace {
using namespace roi;
using namespace roi::cuda;
std::size_t checks=0,windows=0,steps=0,reachable=0;
bool compact=false,report=false;
void check(bool v,int line) {++checks;if(!v)throw std::runtime_error("GPU query check line "+std::to_string(line));}
#define CHECK(...) check((__VA_ARGS__),__LINE__)
template<class E=std::invalid_argument,class F> void rejects(F f) {bool caught=false;try{f();}catch(const E&){caught=true;}CHECK(caught);}
bool nodes_equal(const std::vector<TrackedComponent>& a,const std::vector<TrackedComponent>& b) {
    if(a.size()!=b.size())return false;
    for(std::size_t i=0;i<a.size();++i)if(a[i].label!=b[i].label || a[i].id!=b[i].id)return false;
    return true;
}
void telemetry(const QueryTelemetry& t) {
    CHECK(t.wall_ms>=0 && t.gpu_ms>=0 && t.materialize_ms>=0);
    CHECK(t.peak_device_bytes>=t.resident_bytes+t.scratch_bytes);
}
void record(const char* operation,const QueryTelemetry& t,int scan=-1,bool components=false) {
    if(!report)return;
    std::cout<<"{\"operation\":\""<<operation<<"\",\"performance_sample\":false,\"scan\":"<<scan<<",\"components\":"<<(components?"true":"false")
      <<",\"wall_ms\":"<<t.wall_ms<<",\"gpu_stream_ms\":"<<t.gpu_ms<<",\"materialize_ms\":"<<t.materialize_ms
      <<",\"h2d_bytes\":"<<t.h2d_bytes<<",\"d2h_bytes\":"<<t.d2h_bytes<<",\"examined_candidates\":"<<t.examined_blocks
      <<",\"directory_entries\":"<<t.directory_entries<<",\"candidate_components\":"<<t.candidate_components
      <<",\"resident_bytes\":"<<t.resident_bytes<<",\"scratch_bytes\":"<<t.scratch_bytes<<",\"peak_device_bytes\":"<<t.peak_device_bytes
      <<",\"result_count\":"<<t.result_count<<",\"correctness\":true}\n";
}
void transition(const TrackingTransition& a,const TrackingTransition& b) {
    ++steps;CHECK(a.previous.timestep==b.previous.timestep);CHECK(a.current.snapshot_version==b.current.snapshot_version);
    CHECK(a.edges.size()==b.edges.size());
    for(std::size_t i=0;i<a.edges.size();++i) {
        const auto& x=a.edges[i];const auto& y=b.edges[i];
        CHECK(x.previous_label==y.previous_label && x.current_label==y.current_label);
        CHECK(x.previous_id==y.previous_id && x.current_id==y.current_id);
        CHECK(x.shared_blocks==y.shared_blocks && x.flags==y.flags);
    }
    auto events=[](const auto& x,const auto& y) {
        CHECK(x.size()==y.size());
        for(std::size_t i=0;i<x.size();++i)CHECK(x[i].label==y[i].label && x[i].id==y[i].id && x[i].flags==y[i].flags);
    };
    events(a.previous_events,b.previous_events);events(a.current_events,b.current_events);
}
void window(const Grid& g,const Index& i,const PreparedQueryIndex& cpu,const GpuQueryIndex& gpu,
            QueryWindow w,bool checked=true) {
    ++windows;
    auto blocks_expected=checked?query_blocks_full_scan(g,i,w):cpu.blocks_full_scan(w);
    auto components_expected=checked?query_components_full_scan(g,i,w):cpu.components_full_scan(w);
    CHECK(cpu.blocks_full_scan(w)==blocks_expected);CHECK(cpu.blocks_subwindow(w)==blocks_expected);
    CHECK(cpu.components_full_scan(w)==components_expected);CHECK(cpu.components_subwindow(w)==components_expected);CHECK(cpu.components(w)==components_expected);
    if(checked) {CHECK(query_blocks_subwindow(g,i,w)==blocks_expected);CHECK(query_components(g,i,w)==components_expected);}
    for(auto scan:{WindowScan::full,WindowScan::subwindow}) {
        QueryTelemetry t;CHECK(gpu.window(w,scan,false,&t)==blocks_expected);telemetry(t);record("window",t,static_cast<int>(scan),false);
        CHECK(t.h2d_bytes==0 && t.validation_ms==0 && t.upload_ms==0);CHECK(t.result_count==blocks_expected.size());
        CHECK(gpu.window(w,scan,true,&t)==components_expected);telemetry(t);record("window",t,static_cast<int>(scan),true);
    }
    QueryTelemetry t;CHECK(gpu.window(w,WindowScan::directory,true,&t)==components_expected);telemetry(t);record("window",t,2,true);
}
void spatial() {
    const Grid ring({3,3,1},{0,0,0},{3,3,1});Mask mask(9,1);mask[4]=0;
    auto index=rebuild_mask(ring,mask);PreparedQueryIndex cpu(ring,index);QueryTelemetry setup;GpuQueryIndex gpu(ring,index,&setup);
    CHECK(setup.validation_ms>=0 && setup.upload_ms>=0 && setup.h2d_bytes>0);telemetry(setup);
    CHECK(gpu.window({{1,1,0},{2,2,1}},WindowScan::directory,true).empty());
    CHECK(gpu.window({{0,0,0},{1,1,1}},WindowScan::subwindow,false)==std::vector<BlockId>{0});
    for(auto w:std::vector<QueryWindow>{{{1,1,0},{2,2,1}},{{-1,0,0},{0,3,1}},{{3,0,0},{4,3,1}},{{0,0,1},{3,3,2}},{{-10,-10,-10},{10,10,10}}})window(ring,index,cpu,gpu,w);
    // Caller mutation must affect neither immutable handle.
    index.mask.assign(9,0);index.labels.clear();index.components.clear();
    CHECK(gpu.window({{0,0,0},{3,3,1}},WindowScan::full,false)==cpu.blocks_full_scan({{0,0,0},{3,3,1}}));
    const Grid g({7,4,3},{-3e-6,-2e-6,1e-6},{8e-6,2e-6,5e-6});
    std::mt19937 rng(0x90124);
    for(int kind=0;kind<4;++kind) {
        Mask m(g.size());for(BlockId b=0;b<g.size();++b)m[b]=static_cast<std::uint8_t>(kind==1 || (kind==2 && b%2==0) || (kind==3 && rng()%3==0));
        const auto i=rebuild_mask(g,m);PreparedQueryIndex c(g,i);GpuQueryIndex p(g,i);
        for(BlockId b=0;b<g.size();b+=compact?19:1)window(g,i,c,p,{g.lower(b),g.upper(b)});
        for(int k=0;k<(compact?4:160);++k) {
            QueryWindow w{};
            for(std::size_t a=0;a<3;++a) {
                auto b1=static_cast<BlockId>(rng()%g.size()),b2=static_cast<BlockId>(rng()%g.size());
                double lo=g.lower(b1)[a],hi=g.upper(b2)[a];if(lo>hi)std::swap(lo,hi);
                lo=std::nextafter(lo,(k%2)?-INFINITY:INFINITY);hi=std::nextafter(hi,INFINITY);
                if(!(hi>lo))hi=std::nextafter(lo,INFINITY);
                w.lower_m[a]=lo;w.upper_m[a]=hi;
            }
            window(g,i,c,p,w);
        }
    }
    const auto full=rebuild_mask(g,Mask(g.size(),1));PreparedQueryIndex c(g,full);GpuQueryIndex p(g,full);
    for(BlockId b=1;b<7;++b) {
        auto lo=g.lower(b),hi=g.upper(b);const auto edge=lo[0];
        lo[0]=std::nextafter(edge,-INFINITY);hi[0]=edge;
        CHECK(p.window({lo,hi},WindowScan::subwindow,false)==std::vector<BlockId>{b-1});window(g,full,c,p,{lo,hi});
        lo[0]=edge;hi[0]=std::nextafter(edge,INFINITY);
        CHECK(p.window({lo,hi},WindowScan::subwindow,false)==std::vector<BlockId>{b});window(g,full,c,p,{lo,hi});
    }
}
Index manual(const Grid& g,std::initializer_list<BlockId> active,std::uint64_t v=0) {Mask m(g.size());for(auto b:active)m.at(b)=1;return rebuild_mask(g,m,v);}
void history(const Grid& g,const std::vector<Index>& sequence,bool all_queries=true) {
    GpuQueryIndex first(g,sequence[0]);GpuLineageTracker gpu(first,{0,sequence[0].components.empty()?0:sequence[0].components[0].snapshot_version});
    LineageTracker cpu(g,sequence[0],{0,sequence[0].components.empty()?0:sequence[0].components[0].snapshot_version});
    for(std::size_t f=1;f<sequence.size();++f) {
        auto version=sequence[f].components.empty()?0:sequence[f].components[0].snapshot_version;
        GpuQueryIndex next(g,sequence[f]);QueryTelemetry t;
        transition(gpu.advance(next,{f,version},&t),cpu.advance(g,sequence[f],{f,version}));telemetry(t);
        CHECK(t.examined_blocks==g.size() && t.d2h_bytes>=sizeof(std::uint32_t));
        CHECK(nodes_equal(gpu.frames().back().components,cpu.frames().back().components));
        if(all_queries)for(std::size_t s=0;s<=f;++s)for(const auto& node:cpu.frames()[s].components) {
            ++reachable;CHECK(nodes_equal(gpu.successors({s,node.label},f,&t),cpu.successors({s,node.label},f)));telemetry(t);
        }
    }
}
void temporal() {
    const Grid line({5,1,1},{0,0,0},{5,1,1});
    std::vector<Index> sequence{manual(line,{0,1,2,3,4}),manual(line,{0,1,3,4}),manual(line,{0,1,2,3,4}),manual(line,{}),manual(line,{0})};
    history(line,sequence);
    const auto stats0=rebuild_mask(line,sequence[0].mask,19,std::vector<Counts>(line.size(),{5,3}));
    const auto stats1=rebuild_mask(line,sequence[0].mask,2,std::vector<Counts>(line.size(),{8,7}));
    history(line,{stats0,stats1,sequence[0]});
    GpuQueryIndex first(line,sequence[0]);GpuLineageTracker t(first,{0,0});GpuQueryIndex split(line,sequence[1]);
    const auto& s=t.advance(split,{1,0});CHECK(s.edges.size()==2);CHECK(s.edges[0].shared_blocks==2 && s.edges[1].shared_blocks==2);
    CHECK(s.edges[0].current_id==2 && s.edges[1].current_id==3 && s.edges[0].flags==TrackingEvent::split);
    GpuQueryIndex merge(line,sequence[2]);t.advance(merge,{2,0});auto descendants=t.successors({0,0},2);
    CHECK(descendants.size()==1 && descendants[0].id==4);
    GpuQueryIndex dead(line,sequence[3]);t.advance(dead,{3,0});GpuQueryIndex reused(line,sequence[4]);t.advance(reused,{4,0});
    CHECK(t.successors({0,0},4).empty());CHECK(t.successors({4,0},4)[0].id==5);
    const Grid sparse({3,3,1},{0,0,0},{3,3,1});
    auto a=manual(sparse,{0,1,2,6,7,8}),b=manual(sparse,{0,2,5,6,7,8});history(sparse,{a,b,a,b});
    GpuQueryIndex pa(sparse,a),pb(sparse,b);GpuLineageTracker mt(pa,{0,0});const auto& mm=mt.advance(pb,{1,0});
    CHECK(mm.edges.size()==3);for(const auto& e:mm.edges)CHECK(has_event(e.flags,TrackingEvent::many_to_many));
    CHECK(mm.edges[0].flags==(TrackingEvent::split|TrackingEvent::many_to_many));
    CHECK(mm.edges[2].flags==(TrackingEvent::merge|TrackingEvent::many_to_many));
    const Grid grid({5,3,1},{0,0,0},{5,3,1});
    history(grid,{manual(grid,{0,1,2,3,4,10,11,12,13,14}),manual(grid,{0,5,10,2,7,12,4,9,14}),manual(grid,{0,1,2,3,4,10,11,12,13,14})});
    history(line,{manual(line,{}),manual(line,{}),manual(line,{0,4}),manual(line,{}),manual(line,{0,1}),manual(line,{1,2}),manual(line,{3,4})});
    // Exhaustive five-cell transitions. CPU oracle has independent run/set tests.
    const unsigned limit=compact?4:32;
    for(unsigned x=0;x<limit;++x)for(unsigned y=0;y<limit;++y) {
        Mask ma(5),mb(5);for(unsigned k=0;k<5;++k){ma[k]=static_cast<std::uint8_t>((x>>k)&1);mb[k]=static_cast<std::uint8_t>((y>>k)&1);}
        history(line,{rebuild_mask(line,ma),rebuild_mask(line,mb)});
    }
    std::mt19937 rng(0x1744);const Grid noncubic({7,4,2},{-3e-6,2e-6,0},{4e-6,9e-6,8e-6});
    std::vector<Index> random;for(int f=0;f<(compact?5:30);++f) {Mask m(noncubic.size());for(auto& v:m)v=static_cast<std::uint8_t>(rng()%3==0);random.push_back(rebuild_mask(noncubic,m,static_cast<std::uint64_t>(f)));}
    history(noncubic,random);
}
void contracts() {
    const Grid g({3,1,1},{0,0,0},{3,1,1});auto i=manual(g,{0,2},5);GpuQueryIndex p(g,i);PreparedQueryIndex c(g,i);
    std::vector<Index> bad;auto x=i;x.mask.pop_back();bad.push_back(x);x=i;x.labels.clear();bad.push_back(x);
    x=i;x.mask[0]=2;bad.push_back(x);x=i;x.labels[2]=0;bad.push_back(x);x=i;x.components.clear();bad.push_back(x);
    x=i;std::swap(x.components[0],x.components[1]);bad.push_back(x);x=i;x.components[0].block_count=4;bad.push_back(x);
    x=i;x.components[0].upper_m[0]=2;bad.push_back(x);x=i;x.components[0].centroid_m[0]=NAN;bad.push_back(x);
    for(const auto& b:bad) {rejects([&]{GpuQueryIndex q(g,b);});rejects([&]{PreparedQueryIndex q(g,b);});}
    for(auto w:std::vector<QueryWindow>{{{0,0,0},{0,1,1}},{{NAN,0,0},{3,1,1}},{{0,0,0},{INFINITY,1,1}}}) {
        for(auto mode:{WindowScan::full,WindowScan::subwindow,WindowScan::directory})rejects([&]{p.window(w,mode,true);});
        rejects([&]{c.blocks_subwindow(w);});
    }
    rejects([&]{p.window({{0,0,0},{3,1,1}},WindowScan::directory,false);});
    rejects([&]{GpuLineageTracker t(p,{0,6});});
    GpuLineageTracker t(p,{10,5});rejects([&]{t.advance(p,{10,5});});rejects([&]{t.advance(p,{11,6});});
    rejects([&]{t.successors({0,1},0);});rejects([&]{t.successors({0,0},1);});
    const Grid shifted({3,1,1},{1,0,0},{4,1,1});GpuQueryIndex wrong(shifted,manual(shifted,{0},5));rejects([&]{t.advance(wrong,{11,5});});
    CHECK(t.frames().size()==1);t.advance(p,{11,5});
    rejects<std::overflow_error>([&]{
        const Grid too_large({static_cast<std::size_t>(INT32_MAX)+1,1,1},{0,0,0},{1,1,1});
        GpuQueryIndex impossible(too_large,Index{});
    });
    TrackingLimits limits;limits.max_id=2;GpuLineageTracker ids(p,{0,5},limits);
    GpuQueryIndex joined(g,manual(g,{0,1,2},5));rejects<std::overflow_error>([&]{ids.advance(joined,{1,5});});
    CHECK(ids.frames().size()==1);ids.advance(p,{1,5});CHECK(ids.frames().back().components[1].id==2);
    limits={};limits.max_id=0;GpuQueryIndex empty(g,manual(g,{}));GpuLineageTracker zero(empty,{0,0},limits);
    rejects<std::overflow_error>([&]{zero.advance(p,{1,5});});zero.advance(empty,{1,0});
    limits={};limits.max_frames=0;rejects<std::overflow_error>([&]{GpuLineageTracker none(empty,{0,0},limits);});
    limits={};limits.max_edges=1;GpuLineageTracker edge(p,{0,5},limits);rejects<std::overflow_error>([&]{edge.advance(p,{1,5});});CHECK(edge.frames().size()==1);
    limits={};limits.max_frames=1;GpuLineageTracker frames(p,{0,5},limits);rejects<std::overflow_error>([&]{frames.advance(p,{1,5});});
    rejects([&]{t.successors({1,0},0);});
    limits={};limits.max_nodes=2;GpuLineageTracker nodes(p,{0,5},limits);rejects<std::overflow_error>([&]{nodes.advance(p,{1,5});});
}
void smoke() {
    report=true;
    const Grid g({128,128,128},{-8e-6,-4e-6,1e-6},{8e-6,12e-6,17e-6});
    std::mt19937 rng(0x128901);Mask mask(g.size());for(auto& v:mask)v=static_cast<std::uint8_t>(rng()%20==0);
    auto i=rebuild_mask(g,mask);PreparedQueryIndex c(g,i);QueryTelemetry setup;GpuQueryIndex p(g,i,&setup);
    for(auto w:std::vector<QueryWindow>{{g.lower(0),g.upper(g.size()-1)},{{-1e-6,2e-6,4e-6},{1e-6,5e-6,6e-6}},{{20e-6,0,0},{21e-6,1e-6,1e-6}}})window(g,i,c,p,w);
    for(int k=0;k<64;++k)mask[rng()%mask.size()]^=1;
    auto next=rebuild_mask(g,mask);GpuQueryIndex q(g,next);LineageTracker cpu(g,i,{0,0});GpuLineageTracker gpu(p,{0,0});QueryTelemetry t;
    transition(gpu.advance(q,{1,0},&t),cpu.advance(g,next,{1,0}));telemetry(t);CHECK(t.examined_blocks==g.size());
    for(std::size_t k=0;k<std::min<std::size_t>(16,i.components.size());++k) {
        QueryTelemetry traversal;
        CHECK(nodes_equal(gpu.successors({0,i.components[k].label},1,&traversal),cpu.successors({0,i.components[k].label},1)));
        if(k==0)record("successors",traversal);
    }
    // Machine-readable correctness-run observability; no performance comparison.
    std::cout<<"{\"experiment\":\"gpu-query-smoke\",\"seed\":1214721,\"grid\":[128,128,128],\"performance_sample\":false,\"setup_wall_ms\":"<<setup.wall_ms
      <<",\"setup_validation_ms\":"<<setup.validation_ms<<",\"setup_upload_ms\":"<<setup.upload_ms<<",\"setup_h2d_bytes\":"<<setup.h2d_bytes
      <<",\"overlap_wall_ms\":"<<t.overlap_ms<<",\"overlap_gpu_ms\":"<<t.gpu_ms<<",\"host_assembly_ms\":"<<t.host_assembly_ms
      <<",\"d2h_bytes\":"<<t.d2h_bytes<<",\"peak_device_bytes\":"<<t.peak_device_bytes<<",\"correctness\":true}\n";
}
}
int main(int argc,char** argv) {
    try {
        std::string mode=argc>1?argv[1]:"--all";compact=mode=="--memcheck";
        if(mode=="--small" || mode=="--all" || compact) {spatial();temporal();contracts();}
        if(mode=="--smoke" || mode=="--all")smoke();
        CHECK(mode=="--small" || mode=="--smoke" || mode=="--all" || mode=="--memcheck");
        std::cout<<checks<<" GPU query/tracking checks passed; windows="<<windows<<" transitions="<<steps<<" reachability="<<reachable<<'\n';return 0;
    }catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
