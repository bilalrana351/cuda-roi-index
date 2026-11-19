#include "roi/cuda.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

namespace {
std::size_t checks=0, cases=0;
void check(bool ok, const char* expr, int line) {
    ++checks;
    if (!ok) throw std::runtime_error(std::string("line ")+std::to_string(line)+": "+expr);
}
#define CHECK(...) check((__VA_ARGS__), #__VA_ARGS__, __LINE__)
void same_counts(const std::vector<roi::Counts>& a,const std::vector<roi::Counts>& b) {
    CHECK(a.size()==b.size());
    for (std::size_t i=0;i<a.size();++i) {
        CHECK(a[i].total==b[i].total); CHECK(a[i].high==b[i].high);
    }
}
void same_index(const roi::Grid& g,const roi::Index& a,const roi::Index& b) {
    CHECK(a.mask==b.mask); CHECK(a.labels==b.labels); CHECK(a.components.size()==b.components.size());
    const auto lo=g.lower(0),hi=g.upper(g.size()-1);
    for (std::size_t i=0;i<a.components.size();++i) {
        const auto& x=a.components[i]; const auto& y=b.components[i];
        CHECK(x.label==y.label); CHECK(x.block_count==y.block_count);
        CHECK(x.snapshot_version==y.snapshot_version); CHECK(x.status==y.status);
        CHECK(x.particles.has_value() && y.particles.has_value());
        CHECK(x.particles->total==y.particles->total); CHECK(x.particles->high==y.particles->high);
        for (std::size_t axis=0;axis<3;++axis) {
            const double tolerance=1e-18+2e-11*std::max({hi[axis]-lo[axis],std::abs(lo[axis]),std::abs(hi[axis])});
            CHECK(std::abs(x.lower_m[axis]-y.lower_m[axis])<=tolerance);
            CHECK(std::abs(x.upper_m[axis]-y.upper_m[axis])<=tolerance);
            CHECK(std::abs(x.centroid_m[axis]-y.centroid_m[axis])<=tolerance);
        }
    }
}
void differential(const roi::Grid& g,const roi::RoiConfig& c,const roi::ParticleSnapshot& s,bool rebuild=true) {
    ++cases;
    same_counts(roi::cuda::summarize_particles(g,c,s),roi::summarize(g,c,s));
    if (rebuild) same_index(g,roi::cuda::rebuild_particles(g,c,s,918),roi::rebuild_particles(g,c,s,918));
}
void rejects(const roi::Grid& g,const roi::RoiConfig& c,const roi::ParticleSnapshot& s) {
    bool cpu=false,gpu=false,full=false;
    try { roi::summarize(g,c,s); } catch (const std::invalid_argument&) { cpu=true; }
    try { roi::cuda::summarize_particles(g,c,s); } catch (const std::invalid_argument&) { gpu=true; }
    try { roi::cuda::rebuild_particles(g,c,s); } catch (const std::invalid_argument&) { full=true; }
    CHECK(cpu && gpu && full);
}
void boundaries() {
    // Non-power-of-two lattice and translated unequal micrometre extents expose
    // floor-based binning and FMA differences. Each record occupies a unique bin
    // where possible; explicit totals independently check CPU lookup too.
    const roi::Grid g({17,9,5},{-43e-6,1e-6,-8e-6},{39e-6,70e-6,11e-6});
    roi::ParticleSnapshot s{{"plasma_e","beam_e"},{}};
    std::vector<roi::Counts> expected(g.size());
    for (std::size_t a=0;a<3;++a) for (std::size_t i=1;i<g.shape()[a];++i) {
        std::array<std::size_t,3> xyz{0,0,0}; xyz[a]=i;
        const double edge=g.lower(g.id(xyz))[a];
        for (double v:{std::nextafter(edge,-std::numeric_limits<double>::infinity()),edge,std::nextafter(edge,std::numeric_limits<double>::infinity())}) {
            auto p=g.center(g.id(xyz)); p[a]=v;
            auto bin=xyz; if (v<edge) --bin[a];
            ++expected[g.id(bin)].total;
            s.particles.push_back({p,{0,0,0},0.0});
        }
    }
    const auto lower=g.lower(0),upper=g.upper(g.size()-1);
    s.particles.push_back({lower,{0,0,0},1e100}); ++expected[0].total;
    auto inside=upper; for (double& v:inside) v=std::nextafter(v,-std::numeric_limits<double>::infinity());
    s.particles.push_back({inside,{0,0,0},std::nullopt}); ++expected.back().total;
    same_counts(roi::summarize(g,{},s),expected);
    same_counts(roi::cuda::summarize_particles(g,{},s),expected);
    for (double alpha:{0.,.5,1.}) differential(g,{0,alpha,1},s);
    for (std::size_t a=0;a<3;++a) for (double v:{std::nextafter(lower[a],-std::numeric_limits<double>::infinity()),upper[a],std::numeric_limits<double>::infinity(),std::numeric_limits<double>::quiet_NaN()}) {
        auto invalid=s; invalid.particles.back().position_m[a]=v;
        rejects(g,{},invalid);
    }
}
void thresholds() {
    const roi::Grid g({8,1,1},{0,0,0},{8e-6,1e-6,1e-6});
    std::mt19937_64 rng(0xe11ec7u);
    std::vector<roi::Vec3> momenta{{0,0,0},{1e-320,0,0},{1e-180,-2e-180,3e-180},
        {1e-30,-2e-30,3e-30},{roi::electron_mass_kg*roi::speed_of_light_m_s,0,0},
        {1e-22,-2e-22,3e-22},{1e-10,2e-11,-3e-12},{1e150,2e150,3e150},
        {1e280,0,0},{-1e280,2e279,3e278}};
    for (int i=0;i<512;++i) {
        const double scale=std::pow(10.,-175.+455.*static_cast<double>(rng()%100000)/99999.);
        roi::Vec3 p{};
        for (double& v:p) v=scale*(static_cast<double>(rng()%20001)/10000.-1.);
        momenta.push_back(p);
    }
    for (int i=0;i<512;++i) {
        const double scale=std::pow(10.,-25.+8.*static_cast<double>(rng()%100000)/99999.);
        roi::Vec3 p{};
        for (double& v:p) v=scale*(static_cast<double>(rng()%20001)/10000.-1.);
        momenta.push_back(p);
    }
    for (int exponent:{-27,27}) {
        const double p=std::ldexp(roi::electron_mass_kg*roi::speed_of_light_m_s,exponent);
        for (double v:{std::nextafter(p,0.),p,std::nextafter(p,std::numeric_limits<double>::infinity())})
            momenta.push_back({v,0,0});
    }
    for (std::size_t test=0;test<momenta.size();++test) {
        const auto p=momenta[test]; const double e=roi::kinetic_energy_J(p);
        for (double threshold:{e>0 ? std::nextafter(e,0.) : 0.,e,std::nextafter(e,std::numeric_limits<double>::infinity())}) {
            roi::ParticleSnapshot s{{"selected_e"},{}};
            for (std::size_t b=0;b<8;++b) {
                auto nearby=p;
                // Distinct nextafter momenta, signs and subnormals per bin ensure
                // exact high counts cannot hide individual classification errors.
                for (std::size_t step=0;step<b;++step)
                    nearby[b%3]=std::nextafter(nearby[b%3],b%2 ? std::numeric_limits<double>::infinity() : -std::numeric_limits<double>::infinity());
                s.particles.push_back({g.center(b),nearby,std::nullopt});
            }
            const roi::RoiConfig c{threshold,.5,1};
            const auto cpu=roi::summarize(g,c,s),gpu=roi::cuda::summarize_particles(g,c,s);
            for (std::size_t b=0;b<8;++b) if (cpu[b].high!=gpu[b].high) {
                std::cerr.precision(17);
                std::cerr << "threshold disagreement case=" << test << " block=" << b
                          << " E0=" << threshold << " p=" << s.particles[b].momentum_kg_m_s[0]
                          << ',' << s.particles[b].momentum_kg_m_s[1] << ',' << s.particles[b].momentum_kg_m_s[2] << '\n';
            }
            same_counts(gpu,cpu); ++cases;
            if (test<10) same_index(g,roi::cuda::rebuild_particles(g,c,s),roi::rebuild_particles(g,c,s));
        }
    }
    // Strict E>E0 and inclusive alpha/Nmin; weights do not change denominator.
    const roi::Vec3 p{1e-22,0,0}; const double e=roi::kinetic_energy_J(p);
    roi::ParticleSnapshot s{{"a","b"},{{g.center(0),p,0.},{g.center(0),{0,0,0},1e30}}};
    const auto exact=roi::cuda::summarize_particles(g,{e,.5,1},s);
    CHECK(exact[0].total==2 && exact[0].high==0);
    for (double alpha:{0.,std::nextafter(.5,0.),.5,std::nextafter(.5,1.),1.})
        for (std::uint64_t n:{1u,2u,3u}) differential(g,{std::nextafter(e,0.),alpha,n},s);
}
void validation() {
    const roi::Grid g({2,2,2},{-1,-1,-1},{1,1,1});
    roi::ParticleSnapshot empty{{"electrons"},{}};
    differential(g,{},empty); differential(g,{0,0,1},empty);
    rejects(g,{},{{},{}}); rejects(g,{},{{""},{}}); rejects(g,{},{{"e","e"},{}});
    roi::ParticleSnapshot good{{"explicitly_selected"},{{{0,0,0},{1e-22,0,0},std::nullopt}}};
    for (const auto c:std::vector<roi::RoiConfig>{{-1,.5,1},{std::numeric_limits<double>::quiet_NaN(),.5,1},{std::numeric_limits<double>::infinity(),.5,1},
        {0,-1,1},{0,2,1},{0,std::numeric_limits<double>::quiet_NaN(),1},{0,std::numeric_limits<double>::infinity(),1},{0,.5,0},{0,.5,roi::max_block_count+1}})
        rejects(g,c,good);
    for (double w:{-1.,std::numeric_limits<double>::quiet_NaN(),std::numeric_limits<double>::infinity()}) { auto s=good; s.particles[0].weight=w; rejects(g,{},s); }
    for (std::size_t a=0;a<3;++a) for (double v:{std::numeric_limits<double>::quiet_NaN(),std::numeric_limits<double>::infinity(),-std::numeric_limits<double>::infinity()}) {
        auto s=good; s.particles[0].momentum_kg_m_s[a]=v; rejects(g,{},s);
    }
    for (roi::Vec3 p:std::vector<roi::Vec3>{{1e308,0,0},{1e308,1e308,1e308}}) {
        auto s=good; s.particles[0].momentum_kg_m_s=p; rejects(g,{},s);
    }
    differential(g,{},good);
}
void smoke() {
    constexpr std::uint64_t seed=0x3090b1u;
    std::mt19937_64 rng(seed);
    for (std::size_t side:{32u,128u}) for (std::size_t n:{0u,4096u,1000000u}) {
        const roi::Grid g({side,side,side},{-40e-6,-30e-6,0},{40e-6,30e-6,120e-6});
        roi::ParticleSnapshot s{{"plasma_e","beam_e"},{}}; s.particles.reserve(n);
        for (std::size_t i=0;i<n;++i) {
            auto position=g.center(static_cast<std::size_t>(rng()%g.size()));
            // Include concentrated atomic contention and zero momenta.
            if (i%7==0) position=g.center(0);
            roi::Vec3 p{};
            if (i%5) for (double& v:p) v=(static_cast<double>(rng()%20001)-10000.)*1e-26;
            s.particles.push_back({position,p,i%2 ? std::optional<double>(0.) : std::nullopt});
        }
        const roi::RoiConfig c{roi::kinetic_energy_J({1e-22,0,0}),.5,1};
        differential(g,c,s,false);
        roi::cuda::ParticleTelemetry t;
        const auto gpu=roi::cuda::rebuild_particles(g,c,s,182,&t);
        same_index(g,gpu,roi::rebuild_particles(g,c,s,182));
        CHECK(t.particle_h2d_bytes==n*6*sizeof(double));
        CHECK(t.counts_d2h_bytes==(n ? g.size()*sizeof(roi::Counts) : 0));
        CHECK(t.reconstruction_counts_h2d_bytes==g.size()*sizeof(roi::Counts));
        std::cout << "{\"kind\":\"concurrent_correctness_telemetry\",\"seed\":" << seed
                  << ",\"side\":" << side << ",\"particles\":" << n << ",\"components\":" << gpu.components.size()
                  << ",\"end_to_end_ms\":" << t.end_to_end_ms << ",\"validation_pack_ms\":" << t.host_validation_pack_ms
                  << ",\"particle_pipeline_wall_ms\":" << t.particle_pipeline_ms
                  << ",\"reconstruction_ms\":" << t.reconstruction.end_to_end_ms
                  << ",\"particle_h2d_bytes\":" << t.particle_h2d_bytes << ",\"counts_d2h_bytes\":" << t.counts_d2h_bytes
                  << ",\"reconstruction_counts_h2d_bytes\":" << t.reconstruction_counts_h2d_bytes << "}\n";
    }
}
}
int main(int argc,char** argv) {
    try {
        const std::string mode=argc==2 ? argv[1] : "--all";
        if (mode!="--all" && mode!="--small" && mode!="--smoke") throw std::invalid_argument("usage: [--small|--smoke|--all]");
        if (mode!="--smoke") { validation(); boundaries(); thresholds(); }
        if (mode!="--small") smoke();
        std::cout << "{\"status\":\"pass\",\"mode\":\"" << mode << "\",\"differential_cases\":" << cases << ",\"checks\":" << checks << "}\n";
    } catch(const std::exception& e) { std::cerr << "FAIL " << e.what() << '\n'; return 1; }
}
