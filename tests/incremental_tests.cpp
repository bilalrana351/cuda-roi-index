#include "roi/incremental.hpp"
#include "roi/cuda.hpp"
#include "roi/fixtures.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

namespace {
std::size_t checks=0, frames=0, b2_frames=0;
void check(bool ok, const char* text, int line) {
    ++checks;
    if (!ok) throw std::runtime_error(std::string("line ")+std::to_string(line)+": "+text);
}
#define CHECK(...) check((__VA_ARGS__), #__VA_ARGS__, __LINE__)
template<class E=std::invalid_argument, class F> void rejects(F f) {
    bool caught=false; try { f(); } catch (const E&) { caught=true; } CHECK(caught);
}
void same(const roi::Grid& g, const roi::Index& a, const roi::Index& b) {
    CHECK(a.mask==b.mask); CHECK(a.labels==b.labels); CHECK(a.components.size()==b.components.size());
    const auto lo=g.lower(0), hi=g.upper(g.size()-1);
    for (std::size_t i=0;i<a.components.size();++i) {
        const auto& x=a.components[i]; const auto& y=b.components[i];
        CHECK(x.label==y.label); CHECK(x.block_count==y.block_count);
        CHECK(x.snapshot_version==y.snapshot_version); CHECK(x.status==y.status);
        CHECK(x.particles.has_value()==y.particles.has_value());
        if (x.particles) { CHECK(x.particles->total==y.particles->total); CHECK(x.particles->high==y.particles->high); }
        for (std::size_t axis=0;axis<3;++axis) {
            const double scale=std::max({hi[axis]-lo[axis],std::abs(lo[axis]),std::abs(hi[axis])});
            for (auto pair : {std::pair<double,double>{x.lower_m[axis],y.lower_m[axis]},
                              {x.upper_m[axis],y.upper_m[axis]}, {x.centroid_m[axis],y.centroid_m[axis]}}) {
                CHECK(std::isfinite(pair.first)); CHECK(std::isfinite(pair.second));
                CHECK(std::abs(pair.first-pair.second)<=1e-18+2e-11*scale);
            }
        }
    }
}
void report(const std::string& name, const roi::cuda::IncrementalTelemetry& t) {
    std::cout << "{\"kind\":\"concurrent_correctness_smoke\",\"case\":\"" << name
        << "\",\"path\":\"" << roi::cuda::incremental_path_name(t.path)
        << "\",\"activations\":" << t.activations << ",\"deletions\":" << t.deletions
        << ",\"repair_blocks\":" << t.repair_blocks << ",\"repair_fraction\":" << t.repair_fraction
        << ",\"threshold\":" << t.repair_fraction_threshold << ",\"connectivity_blocks\":" << t.connectivity_blocks
        << ",\"affected_old_components\":" << t.affected_old_components
        << ",\"affected_old_blocks\":" << t.affected_old_blocks << ",\"affected_old_sizes\":[";
    for (std::size_t i=0;i<t.affected_old_sizes.size();++i) std::cout << (i ? "," : "") << t.affected_old_sizes[i];
    std::cout << "],\"reused_components\":" << t.reused_components << ",\"repaired_components\":" << t.repaired_components
        << ",\"h2d_bytes\":" << t.h2d_bytes << ",\"d2h_bytes\":" << t.d2h_bytes
        << ",\"resident_bytes\":" << t.resident_bytes << ",\"scratch_bytes\":" << t.scratch_bytes
        << ",\"peak_device_bytes\":" << t.peak_device_bytes << ",\"host_directory_bytes\":" << t.host_directory_bytes
        << ",\"end_to_end_ms\":" << t.end_to_end_ms << ",\"allocation_wall_ms\":" << t.allocation_wall_ms
        << ",\"input_wall_ms\":" << t.input_wall_ms << ",\"selection_wall_ms\":" << t.selection_wall_ms
        << ",\"materialization_wall_ms\":" << t.materialization_wall_ms
        << ",\"host_metadata_wall_ms\":" << t.host_metadata_wall_ms
        << ",\"classification_gpu_ms\":" << t.classification_gpu_ms << ",\"selection_gpu_ms\":" << t.selection_gpu_ms
        << ",\"connectivity_gpu_ms\":" << t.connectivity_gpu_ms << ",\"geometry_gpu_ms\":" << t.geometry_gpu_ms << "}\n";
}
roi::Index verify(roi::cuda::IncrementalIndex& engine, const roi::Grid& g, const roi::Mask& mask,
                  std::uint64_t version, const std::optional<std::vector<roi::Counts>>& stats,
                  bool b2=false, roi::cuda::IncrementalTelemetry* telemetry=nullptr) {
    roi::cuda::IncrementalTelemetry t;
    auto out=engine.update_mask(mask,version,stats,&t); ++frames;
    same(g,out,roi::rebuild_mask(g,mask,version,stats));
    if (b2) { same(g,out,roi::cuda::rebuild_mask(g,mask,version,stats)); ++b2_frames; }
    CHECK(t.resident_bytes==g.size()*6); CHECK(t.peak_device_bytes==t.resident_bytes+t.scratch_bytes);
    CHECK(t.h2d_bytes==g.size()); CHECK(t.d2h_bytes>=g.size()*5);
    CHECK(t.affected_old_components==t.affected_old_sizes.size());
    if (telemetry) *telemetry=t;
    return out;
}
void fixtures() {
    for (const auto& seq : roi::topology_fixtures()) {
        roi::cuda::IncrementalIndex engine(seq.grid,{roi::cuda::IncrementalMode::repair,0});
        std::uint64_t version=1;
        for (const auto& frame : seq.frames) {
            auto out=verify(engine,seq.grid,frame.mask,version++,std::nullopt,true);
            std::vector<roi::BlockId> expected(seq.grid.size(),roi::inactive);
            for (const auto& members : frame.expected_partition)
                for (auto b : members) expected[b]=*std::min_element(members.begin(),members.end());
            CHECK(out.labels==expected);
        }
    }
}
void targeted() {
    const roi::Grid g({17,3,2},{-8e-6,-3e-6,1e-6},{9e-6,3e-6,5e-6});
    roi::Mask m(g.size());
    roi::cuda::IncrementalIndex engine(g,{roi::cuda::IncrementalMode::repair,0});
    roi::cuda::IncrementalTelemetry t;
    m[0]=m[4]=m[8]=m[12]=1; m[g.id({16,2,1})]=1;
    const auto before=verify(engine,g,m,1,std::nullopt,true,&t);
    CHECK(t.path==roi::cuda::IncrementalPath::initial_full);
    // A chain joins four old islands while a distant component keeps exact geometry.
    for (std::size_t b=1;b<12;++b) m[b]=1;
    auto after=verify(engine,g,m,2,std::nullopt,true,&t);
    CHECK(t.activations==9); CHECK(t.affected_old_components==4); CHECK(t.repair_blocks==13);
    CHECK(t.reused_components==1); CHECK(t.path==roi::cuda::IncrementalPath::repair);
    CHECK(after.components.back().centroid_m==before.components.back().centroid_m);
    CHECK(after.components.back().lower_m==before.components.back().lower_m);
    CHECK(after.components.back().upper_m==before.components.back().upper_m);
    // Canonical minimum deletion and bridge deletion; removal of entire distant component.
    m[0]=0; m[6]=0; m[g.id({16,2,1})]=0;
    verify(engine,g,m,3,std::nullopt,true,&t);
    CHECK(t.deletions==3); CHECK(t.affected_old_components==2); CHECK(t.reused_components==0);
    std::vector<roi::Counts> stats(g.size(),{3,2});
    after=verify(engine,g,m,4,stats,true,&t);
    CHECK(t.path==roi::cuda::IncrementalPath::statistics_only); CHECK(t.connectivity_blocks==0);
    CHECK(t.reused_components==2);
    stats[1]={15,9};
    verify(engine,g,m,5,stats,true,&t); CHECK(t.connectivity_blocks==0);
    verify(engine,g,m,6,std::nullopt,true);
    verify(engine,g,m,7,stats,true);
    // Alternative surviving path around deletion at (2,1,0).
    m.assign(g.size(),0);
    for (std::size_t x=0;x<5;++x) {m[g.id({x,0,0})]=1; m[g.id({x,1,0})]=1;}
    verify(engine,g,m,8,stats,true);
    m[g.id({2,1,0})]=0;
    after=verify(engine,g,m,9,stats,true); CHECK(after.components.size()==1);
    // Edge/corner contact stays disconnected, and simultaneous distant add/delete.
    m.assign(g.size(),0); m[g.id({0,0,0})]=m[g.id({1,1,0})]=m[g.id({2,2,1})]=1;
    after=verify(engine,g,m,10,stats,true); CHECK(after.components.size()==3);
    m.assign(g.size(),0); verify(engine,g,m,11,stats,true);
    verify(engine,g,m,12,std::nullopt,true,&t); CHECK(t.path==roi::cuda::IncrementalPath::statistics_only);
    // Rule boundary: fraction equals threshold => repair; greater => adaptive full.
    engine.set_policy({roi::cuda::IncrementalMode::adaptive,0});
    m[0]=1; verify(engine,g,m,13,stats,true,&t); CHECK(t.path==roi::cuda::IncrementalPath::adaptive_full);
    engine.set_policy({roi::cuda::IncrementalMode::adaptive,2.0/static_cast<double>(g.size())});
    m[1]=1; verify(engine,g,m,14,stats,true,&t); CHECK(t.path==roi::cuda::IncrementalPath::repair);
    engine.set_policy({roi::cuda::IncrementalMode::always_full,1});
    verify(engine,g,m,15,stats,true,&t); CHECK(t.path==roi::cuda::IncrementalPath::forced_full);
    engine.reset(); CHECK(!engine.initialized());
    verify(engine,g,m,16,stats,true,&t); CHECK(t.path==roi::cuda::IncrementalPath::initial_full);
    // Independent instances on the same grid.
    roi::cuda::IncrementalIndex second(g);
    roi::Mask empty(g.size()); verify(second,g,empty,17,std::nullopt,true);
    verify(engine,g,m,18,stats,true);
}
void randomized() {
    const roi::Grid g({13,9,5},{-40e-6,-30e-6,0},{40e-6,30e-6,120e-6});
    for (unsigned seed : {0xB3A1u,0xB3A2u,0xB3A3u}) {
        std::mt19937 rng(seed);
        roi::cuda::IncrementalIndex forced(g,{roi::cuda::IncrementalMode::repair,0});
        roi::cuda::IncrementalIndex adaptive(g,{roi::cuda::IncrementalMode::adaptive,.15});
        roi::Mask m(g.size()); std::vector<roi::Counts> stats(g.size());
        for (unsigned frame=0;frame<90;++frame) {
            // Dense rewrites, local toggles, no-change frames, and simultaneous changes.
            if (frame%13==0) for (auto& bit : m) bit=static_cast<std::uint8_t>(rng()%100<(frame*7)%101);
            else if (frame%7) for (unsigned change=0;change<1+frame%43;++change) m[rng()%m.size()]^=1;
            for (auto& c : stats) {c.total=rng()%1000; c.high=rng()%(c.total+1);}
            const auto s=frame%4 ? std::optional<std::vector<roi::Counts>>(stats) : std::nullopt;
            verify(forced,g,m,frame,s,frame%17==0);
            verify(adaptive,g,m,frame,s,frame%17==0);
        }
    }
}
void summaries_validation() {
    const roi::Grid g({8,1,1},{0,0,0},{8e-6,1e-6,1e-6});
    roi::cuda::IncrementalIndex engine(g);
    std::vector<roi::Counts> stats{{0,0},{3,2},{4,1},{4,2},{4,3},{6,3},
        {roi::max_block_count,roi::max_block_count-1},{roi::max_block_count,roi::max_block_count}};
    std::uint64_t v=0;
    for (double alpha : {0.,1.,.5,std::nextafter(.5,0.),std::nextafter(.5,1.),2./3.,
                         std::nextafter(2./3.,0.),std::nextafter(2./3.,1.)})
        for (std::uint64_t minimum : {std::uint64_t{1},std::uint64_t{4},roi::max_block_count}) {
            const roi::RoiConfig config{0,alpha,minimum}; roi::cuda::IncrementalTelemetry t;
            const auto out=engine.update_summaries(config,stats,++v,&t); ++frames;
            same(g,out,roi::rebuild_summaries(g,config,stats,v));
            same(g,out,roi::cuda::rebuild_summaries(g,config,stats,v)); ++b2_frames;
            CHECK(t.h2d_bytes==stats.size()*sizeof(roi::Counts));
        }
    CHECK(engine.initialized());
    rejects([&]{engine.update_mask({1});}); CHECK(engine.initialized());
    rejects([&]{engine.update_mask(roi::Mask(8,2));}); CHECK(engine.initialized());
    rejects([&]{engine.update_mask(roi::Mask(8),0,std::vector<roi::Counts>(1));});
    auto bad=stats; bad[0]={1,2}; rejects([&]{engine.update_summaries({},bad);});
    bad=stats; bad[0]={roi::max_block_count+1,0}; rejects([&]{engine.update_summaries({},bad);});
    for (const auto config : std::vector<roi::RoiConfig>{{-1,.5,1},{0,-1,1},{0,NAN,1},{0,1.1,1},{0,.5,0}})
        rejects([&]{engine.update_summaries(config,stats);});
    rejects([&]{engine.set_policy({roi::cuda::IncrementalMode::adaptive,NAN});});
    rejects([&]{engine.set_policy({roi::cuda::IncrementalMode::adaptive,2});});
    rejects([&]{engine.set_policy({static_cast<roi::cuda::IncrementalMode>(-1),.5});});
    verify(engine,g,roi::Mask(8,1),42,stats,true);
    const roi::Grid huge({static_cast<std::size_t>(std::numeric_limits<unsigned int>::max())+1,1,1},
                         {0,0,0},{1,1,1});
    rejects([&]{roi::cuda::IncrementalIndex invalid(huge);});
    const roi::Grid many({2048,1,1},{0,0,0},{2048e-6,1e-6,1e-6});
    roi::cuda::IncrementalIndex overflow(many,{roi::cuda::IncrementalMode::repair,0});
    std::vector<roi::Counts> maximum(2048,{roi::max_block_count,roi::max_block_count});
    auto mask=roi::Mask(2048,1); verify(overflow,many,mask,1,std::nullopt,true);
    // Overflow on a statistics-only update invalidates; next valid update rebuilds.
    rejects<std::overflow_error>([&]{overflow.update_mask(mask,2,maximum);}); CHECK(!overflow.initialized());
    maximum.back().total--; maximum.back().high--;
    roi::cuda::IncrementalTelemetry t;
    verify(overflow,many,mask,3,maximum,true,&t); CHECK(t.path==roi::cuda::IncrementalPath::initial_full);
    maximum.back()={roi::max_block_count,roi::max_block_count}; mask[1024]=0;
    verify(overflow,many,mask,4,maximum,true);
}
void smoke() {
    const roi::Grid g({128,128,128},{-40e-6,-30e-6,0},{40e-6,30e-6,120e-6});
    roi::cuda::IncrementalIndex engine(g,{roi::cuda::IncrementalMode::repair,0});
    roi::Mask m(g.size()); std::vector<roi::Counts> stats(g.size());
    std::mt19937 rng(0x128B3u);
    for (std::size_t b=0;b<m.size();++b) {m[b]=static_cast<std::uint8_t>(rng()%100<5); stats[b]={1+b%23,b%2};}
    roi::cuda::IncrementalTelemetry t;
    verify(engine,g,m,1,stats,true,&t); report("128_initial_5percent_seed_128B3",t);
    for (std::size_t z=62;z<66;++z) for (std::size_t y=62;y<66;++y) for (std::size_t x=62;x<66;++x) m[g.id({x,y,z})]^=1;
    verify(engine,g,m,2,stats,true,&t); report("128_localized_64toggles",t);
    CHECK(t.path==roi::cuda::IncrementalPath::repair); CHECK(t.connectivity_blocks==t.repair_blocks);
    for (unsigned change=0;change<2000;++change) m[rng()%m.size()]^=1;
    verify(engine,g,m,3,stats,true,&t); report("128_dispersed_2000draws",t);
    m.assign(g.size(),0);
    // Two thick slabs connected exclusively by a single-block bridge.
    for (std::size_t z=0;z<128;++z) for (std::size_t y=0;y<128;++y) for (std::size_t x=0;x<128;++x)
        if (x<63 || x>63) m[g.id({x,y,z})]=1;
    const auto bridge=g.id({63,64,64}); m[bridge]=1;
    engine.reset(); verify(engine,g,m,4,stats,true,&t); report("128_slabs_initial",t);
    m[bridge]=0;
    const auto split=verify(engine,g,m,5,stats,true,&t); report("128_one_bridge_forced_repair",t);
    CHECK(t.repair_fraction>.98); CHECK(t.deletions==1); CHECK(split.components.size()==2);
    CHECK(t.path==roi::cuda::IncrementalPath::repair); CHECK(t.affected_old_components==1);
    // Repeat the same bridge workload with adaptive selection enabled.
    m[bridge]=1; engine.set_policy({roi::cuda::IncrementalMode::adaptive,.25});
    verify(engine,g,m,6,stats,true,&t); report("128_one_bridge_adaptive_merge",t);
    CHECK(t.path==roi::cuda::IncrementalPath::adaptive_full);
    m[bridge]=0; verify(engine,g,m,7,stats,true,&t); report("128_one_bridge_adaptive_split",t);
    CHECK(t.path==roi::cuda::IncrementalPath::adaptive_full);
    stats[0]={50,25}; verify(engine,g,m,8,stats,true,&t); report("128_statistics_only",t);
    CHECK(t.path==roi::cuda::IncrementalPath::statistics_only); CHECK(t.connectivity_blocks==0);
}
} // namespace
int main(int argc, char** argv) {
    try {
        const std::string mode=argc==2 ? argv[1] : "--all";
        if (mode!="--all" && mode!="--small" && mode!="--smoke") throw std::invalid_argument("use --small, --smoke or --all");
        if (mode!="--smoke") {fixtures(); targeted(); randomized(); summaries_validation();}
        if (mode!="--small") smoke();
        std::cout << "{\"status\":\"pass\",\"mode\":\"" << mode << "\",\"cpu_differential_frames\":" << frames
                  << ",\"b2_differential_frames\":" << b2_frames << ",\"checks\":" << checks << "}\n";
    } catch (const std::exception& e) {std::cerr << "FAIL " << e.what() << '\n'; return 1;}
}
