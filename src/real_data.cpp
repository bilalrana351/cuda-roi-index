#include "roi/particle_io.hpp"
#include "roi/cuda.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
namespace {
void u(std::ostream& s,std::uint64_t v) {for(int i=0;i<8;++i)s.put(static_cast<char>(v>>(8*i)));}
void same(const roi::Index& a,const roi::Index& b) {
    if(a.mask!=b.mask || a.labels!=b.labels || a.components.size()!=b.components.size())throw std::runtime_error("CPU/CUDA topology mismatch");
    for(std::size_t i=0;i<a.components.size();++i) {
        auto& x=a.components[i];auto& y=b.components[i];
        if(x.label!=y.label || x.block_count!=y.block_count || x.snapshot_version!=y.snapshot_version || x.status!=y.status || !x.particles || !y.particles || x.particles->total!=y.particles->total || x.particles->high!=y.particles->high)throw std::runtime_error("CPU/CUDA directory mismatch");
        for(unsigned j=0;j<3;++j) {
            if(!std::isfinite(x.lower_m[j]) || !std::isfinite(x.upper_m[j]) || !std::isfinite(x.centroid_m[j]) ||
               !std::isfinite(y.lower_m[j]) || !std::isfinite(y.upper_m[j]) || !std::isfinite(y.centroid_m[j]))throw std::runtime_error("CPU/CUDA non-finite geometry");
            if(x.lower_m[j]!=y.lower_m[j] || x.upper_m[j]!=y.upper_m[j] || std::abs(x.centroid_m[j]-y.centroid_m[j])>1e-18+2e-11*std::max(std::abs(x.lower_m[j]),std::abs(x.upper_m[j])))throw std::runtime_error("CPU/CUDA geometry mismatch");
        }
    }
}
}
int main(int argc,char** argv) {
    try {
        if(argc!=7)throw std::invalid_argument("usage: real_data input.bin counts.bin E0_eV alpha Nmin parity(0/1)");
        const auto begin=std::chrono::steady_clock::now();
        auto f=roi::read_particle_file(argv[1]);roi::Grid grid(f.shape,f.lower_m,f.upper_m);
        roi::RoiConfig cfg{std::stod(argv[3])*1.602176634e-19,std::stod(argv[4]),std::stoull(argv[5])};cfg.validate();
        auto counts=roi::summarize(grid,cfg,f.snapshot);auto index=roi::rebuild_summaries(grid,cfg,counts,f.iteration);
        bool parity=std::string(argv[6])=="1";
        if(parity) {
            const auto gpu=roi::cuda::summarize_particles(grid,cfg,f.snapshot);
            if(gpu.size()!=counts.size())throw std::runtime_error("GPU summary size mismatch");
            for(std::size_t i=0;i<counts.size();++i)if(gpu[i].total!=counts[i].total || gpu[i].high!=counts[i].high)throw std::runtime_error("CPU/CUDA per-block count mismatch at "+std::to_string(i));
            const auto gpu_index=roi::cuda::rebuild_particles(grid,cfg,f.snapshot,f.iteration);same(index,gpu_index);
        }
        std::ofstream out(argv[2],std::ios::binary);out.write("ROICNT02",8);u(out,counts.size());
        for(const auto& c:counts){u(out,c.total);u(out,c.high);}
        out.write(reinterpret_cast<const char*>(index.mask.data()),static_cast<std::streamsize>(index.mask.size()));
        if(!out)throw std::runtime_error("summary write failure");
        std::uint64_t high=0,occupied=0;for(const auto& c:counts){high+=c.high;occupied+=c.total>0;}
        std::size_t largest=0;for(const auto& c:index.components)largest=std::max(largest,c.block_count);
        std::cout<<std::setprecision(17)<<"{\"iteration\":"<<f.iteration<<",\"particles\":"<<f.snapshot.particles.size()<<",\"grid\":"<<f.shape[0]<<",\"high_particles\":"<<high<<",\"occupied_blocks\":"<<occupied<<",\"active_blocks\":"<<std::count(index.mask.begin(),index.mask.end(),std::uint8_t{1})<<",\"components\":"<<index.components.size()<<",\"largest_component\":"<<largest<<",\"cpu_cuda_exact\":"<<(parity?"true":"null")<<",\"wall_s_smoke\":"<<std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count()<<"}\n";
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
