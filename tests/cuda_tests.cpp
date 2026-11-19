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
std::size_t checks = 0, cases = 0;
void check(bool ok, const char* expression, int line) {
    ++checks;
    if (!ok) throw std::runtime_error(std::string("line ")+std::to_string(line)+": "+expression);
}
#define CHECK(...) check((__VA_ARGS__), #__VA_ARGS__, __LINE__)
template<class Exception = std::invalid_argument, class F> void rejects(F f) {
    bool caught = false;
    try { f(); } catch (const Exception&) { caught = true; }
    CHECK(caught);
}
void close(double actual, double expected, double scale_m) {
    CHECK(std::isfinite(actual)); CHECK(std::isfinite(expected));
    // Absolute floor is one attometre; relative part uses physical domain scale,
    // never max(1 metre,...), which would conceal errors on LWFA geometries.
    CHECK(std::abs(actual-expected) <= 1e-18 + 2e-11*scale_m);
}
void same(const roi::Grid& g, const roi::Index& a, const roi::Index& b) {
    ++cases;
    CHECK(a.mask == b.mask); CHECK(a.labels == b.labels);
    CHECK(a.components.size() == b.components.size());
    const auto lo=g.lower(0), hi=g.upper(g.size()-1);
    for (std::size_t i=0; i<a.components.size(); ++i) {
        const auto& x=a.components[i]; const auto& y=b.components[i];
        CHECK(x.label == y.label); CHECK(x.block_count == y.block_count);
        CHECK(x.snapshot_version == y.snapshot_version); CHECK(x.status == y.status);
        CHECK(x.particles.has_value() == y.particles.has_value());
        if (x.particles) {
            CHECK(x.particles->total == y.particles->total);
            CHECK(x.particles->high == y.particles->high);
        }
        for (std::size_t axis=0; axis<3; ++axis) {
            const double scale=std::max({hi[axis]-lo[axis],std::abs(lo[axis]),std::abs(hi[axis])});
            close(x.lower_m[axis],y.lower_m[axis],scale);
            close(x.upper_m[axis],y.upper_m[axis],scale);
            close(x.centroid_m[axis],y.centroid_m[axis],scale);
        }
    }
}
void fixtures() {
    for (const auto& seq : roi::topology_fixtures()) for (const auto& frame : seq.frames) {
        const auto gpu=roi::cuda::rebuild_mask(seq.grid,frame.mask,987);
        same(seq.grid,gpu,roi::rebuild_mask(seq.grid,frame.mask,987));
        std::vector<roi::BlockId> expected(seq.grid.size(),roi::inactive);
        for (const auto& group : frame.expected_partition)
            for (auto b : group) expected[b]=*std::min_element(group.begin(),group.end());
        CHECK(gpu.labels == expected);
    }
    const roi::Grid geometry({4,2,1},{-4e-6,-2e-6,10e-6},{4e-6,6e-6,12e-6});
    const auto out=roi::cuda::rebuild_mask(geometry,{1,1,1,0,0,0,1,0});
    const auto& c=out.components.at(0);
    CHECK(c.label == 0 && c.block_count == 4);
    const roi::Vec3 lo{-4e-6,-2e-6,10e-6}, hi{2e-6,6e-6,12e-6}, mean{-0.5e-6,1e-6,11e-6};
    for (std::size_t a=0;a<3;++a) {
        close(c.lower_m[a],lo[a],12e-6); close(c.upper_m[a],hi[a],12e-6);
        close(c.centroid_m[a],mean[a],12e-6);
    }
}
void random_independent() {
    const roi::Grid g({4,3,2},{-2e-6,-3e-6,-4e-6},{2e-6,3e-6,4e-6});
    std::mt19937 rng(0x6c554441u);
    for (int trial=0;trial<200;++trial) {
        roi::Mask m(24);
        std::vector<roi::Counts> stats(24);
        for (std::size_t b=0;b<24;++b) {
            m[b]=static_cast<std::uint8_t>(rng()%100 < static_cast<unsigned>(trial%101));
            stats[b]={rng()%1000,0}; stats[b].high=rng()%(stats[b].total+1);
        }
        const auto out=roi::cuda::rebuild_mask(g,m,42,stats);
        same(g,out,roi::rebuild_mask(g,m,42,stats));
        bool reach[24][24]{};
        for (int i=0;i<24;++i) for (int j=0;j<24;++j) {
            const int dist=std::abs(i%4-j%4)+std::abs((i/4)%3-(j/4)%3)+std::abs(i/12-j/12);
            reach[i][j]=m[static_cast<std::size_t>(i)] && m[static_cast<std::size_t>(j)] && dist<=1;
        }
        for (int k=0;k<24;++k) for (int i=0;i<24;++i) for (int j=0;j<24;++j)
            reach[i][j]=reach[i][j] || (reach[i][k] && reach[k][j]);
        for (std::size_t b=0;b<24;++b) {
            roi::BlockId label=roi::inactive;
            for (std::size_t a=0;a<24;++a) if (reach[b][a]) { label=a; break; }
            CHECK(out.labels[b] == label);
        }
        // Independently sum explicit coordinates, not Grid/CPU metadata methods.
        for (const auto& c : out.components) {
            roi::Vec3 sum{}; std::size_t count=0; roi::Counts total{};
            for (std::size_t b=0;b<24;++b) if (out.labels[b] == c.label) {
                ++count; total.total+=stats[b].total; total.high+=stats[b].high;
                sum[0]+=(-1.5+static_cast<double>(b%4))*1e-6;
                sum[1]+=(-2+2*static_cast<double>((b/4)%3))*1e-6;
                sum[2]+=(-2+4*static_cast<double>(b/12))*1e-6;
            }
            CHECK(count == c.block_count); CHECK(c.particles->total == total.total);
            CHECK(c.particles->high == total.high);
            for (std::size_t a=0;a<3;++a) close(c.centroid_m[a],sum[a]/static_cast<double>(count),8e-6);
        }
        const roi::RoiConfig config{0,static_cast<double>(trial%11)/10,1+static_cast<std::uint64_t>(trial%50)};
        same(g,roi::cuda::rebuild_summaries(g,config,stats,7),roi::rebuild_summaries(g,config,stats,7));
    }
    // Irregular dimensions exercise row/plane boundaries and union scheduling.
    for (int trial=0;trial<25;++trial) {
        const roi::Grid irregular({17,9,5},{-0.00004,-0.00003,0},{0.00004,0.00003,0.00012});
        roi::Mask m(irregular.size());
        for (auto& bit : m) bit=static_cast<std::uint8_t>(rng()%100<45);
        const auto cpu=roi::rebuild_mask(irregular,m);
        for (int repeat=0;repeat<3;++repeat) same(irregular,roi::cuda::rebuild_mask(irregular,m),cpu);
    }
}
void thresholds_validation() {
    const roi::Grid g({8,1,1},{0,0,0},{8e-6,1e-6,1e-6});
    const std::vector<roi::Counts> s{{0,0},{3,2},{4,1},{4,2},{4,3},{6,3},
                                  {roi::max_block_count,roi::max_block_count-1},
                                  {roi::max_block_count,roi::max_block_count}};
    for (double alpha : {0.,1.,0.5,std::nextafter(0.5,0.),std::nextafter(0.5,1.),
                         2./3.,std::nextafter(2./3.,0.),std::nextafter(2./3.,1.)})
        for (std::uint64_t minimum : {std::uint64_t{1},std::uint64_t{4},roi::max_block_count}) {
            const roi::RoiConfig c{0,alpha,minimum};
            same(g,roi::cuda::rebuild_summaries(g,c,s,15),roi::rebuild_summaries(g,c,s,15));
        }
    auto changed=s; changed[3]={8,4};
    const auto before=roi::cuda::rebuild_summaries(g,{},s);
    const auto after=roi::cuda::rebuild_summaries(g,{},changed);
    CHECK(before.mask == after.mask); CHECK(before.labels == after.labels);
    CHECK(after.components.at(1).particles->total == before.components.at(1).particles->total+4);
    for (const auto c : std::vector<roi::RoiConfig>{{-1,.5,1},{NAN,.5,1},{INFINITY,.5,1},
        {0,-.1,1},{0,1.1,1},{0,NAN,1},{0,INFINITY,1},{0,.5,0},{0,.5,roi::max_block_count+1}})
        rejects([&]{roi::cuda::rebuild_summaries(g,c,s);});
    rejects([&]{roi::cuda::rebuild_summaries(g,{},{{1,0}});});
    auto invalid=s; invalid[0]={1,2};
    rejects([&]{roi::cuda::rebuild_summaries(g,{},invalid);});
    rejects([&]{roi::cuda::rebuild_mask(g,roi::Mask(8,0),0,invalid);});
    invalid=s; invalid[0]={roi::max_block_count+1,0};
    rejects([&]{roi::cuda::rebuild_summaries(g,{},invalid);});
    rejects([&]{roi::cuda::rebuild_mask(g,{1});});
    rejects([&]{roi::cuda::rebuild_mask(g,roi::Mask(8,2));});
    rejects([&]{roi::cuda::rebuild_mask(g,roi::Mask(8,0),0,std::vector<roi::Counts>(1));});
    const roi::Grid huge({static_cast<std::size_t>(std::numeric_limits<unsigned int>::max())+1,1,1},
                         {0,0,0},{1,1,1});
    rejects([&]{roi::cuda::rebuild_mask(huge,{});});
    const roi::Grid many({2048,1,1},{0,0,0},{2048e-6,1e-6,1e-6});
    std::vector<roi::Counts> maximum(2048,{roi::max_block_count,roi::max_block_count});
    rejects<std::overflow_error>([&]{roi::cuda::rebuild_mask(many,roi::Mask(2048,1),0,maximum);});
    rejects<std::overflow_error>([&]{roi::rebuild_mask(many,roi::Mask(2048,1),0,maximum);});
    // UINT64_MAX is valid; just one more must fail. Disconnected/unused counts
    // must not cause a conservative global-sum rejection.
    maximum.back().total--; maximum.back().high--;
    same(many,roi::cuda::rebuild_mask(many,roi::Mask(2048,1),0,maximum),
              roi::rebuild_mask(many,roi::Mask(2048,1),0,maximum));
    maximum.back()={roi::max_block_count,roi::max_block_count};
    auto separated=roi::Mask(2048,1); separated[1024]=0;
    same(many,roi::cuda::rebuild_mask(many,separated,0,maximum),roi::rebuild_mask(many,separated,0,maximum));
    same(many,roi::cuda::rebuild_summaries(many,{0,1,1},std::vector<roi::Counts>(2048,{roi::max_block_count,0})),
              roi::rebuild_summaries(many,{0,1,1},std::vector<roi::Counts>(2048,{roi::max_block_count,0})));
    const roi::Grid large_coords({4,3,2},{-8e307,-2e307,1e307},{8e307,2e307,3e307});
    same(large_coords,roi::cuda::rebuild_mask(large_coords,roi::Mask(24,1)),
                      roi::rebuild_mask(large_coords,roi::Mask(24,1)));
}
void smoke() {
    std::mt19937 rng(0x3090u);
    for (std::size_t side : {32u,64u,128u}) {
        const roi::Grid g({side,side,side},{-40e-6,-30e-6,0},{40e-6,30e-6,120e-6});
        for (const std::string shape : {"empty","full","fragmented","filament","random"}) {
            // Keep 128^3 bounded: four deterministic smoke shapes, random at 32/64.
            if (side == 128 && shape == "random") continue;
            roi::Mask m(g.size(),0);
            std::vector<roi::Counts> stats(g.size());
            for (std::size_t b=0;b<g.size();++b) {
                const auto xyz=g.coordinates(b);
                if (shape == "full") m[b]=1;
                if (shape == "fragmented") m[b]=static_cast<std::uint8_t>((xyz[0]+xyz[1]+xyz[2])%2==0);
                if (shape == "filament") m[b]=static_cast<std::uint8_t>(xyz[1]==side/2 && xyz[2]==side/2);
                if (shape == "random") m[b]=static_cast<std::uint8_t>(rng()%100<35);
                stats[b]={1+b%13,m[b] ? 1+b%13 : 0};
            }
            roi::cuda::Telemetry telemetry;
            // Summary entrypoint proves GPU classification on all smoke grids.
            const auto gpu=roi::cuda::rebuild_summaries(g,{0,1,1},stats,123,&telemetry);
            same(g,gpu,roi::rebuild_summaries(g,{0,1,1},stats,123)); CHECK(gpu.mask == m);
            std::cout << "{\"kind\":\"concurrent_smoke_telemetry\",\"side\":" << side
                      << ",\"shape\":\"" << shape << "\",\"components\":" << gpu.components.size()
                      << ",\"end_to_end_ms\":" << telemetry.end_to_end_ms
                      << ",\"gpu_pipeline_wall_ms\":" << telemetry.gpu_pipeline_ms
                      << ",\"host_assembly_ms\":" << telemetry.host_assembly_ms << "}\n";
        }
    }
}
} // namespace
int main(int argc, char** argv) {
    try {
        const std::string mode=argc==2 ? argv[1] : "--all";
        if (mode != "--all" && mode != "--small" && mode != "--smoke")
            throw std::invalid_argument("usage: roi_cuda_tests [--small|--smoke|--all]");
        if (mode != "--smoke") { fixtures(); random_independent(); thresholds_validation(); }
        if (mode != "--small") smoke();
        std::cout << "{\"status\":\"pass\",\"mode\":\"" << mode << "\",\"differential_cases\":" << cases
                  << ",\"checks\":" << checks << "}\n";
    } catch (const std::exception& e) { std::cerr << "FAIL " << e.what() << '\n'; return 1; }
}
