#include "roi/particle_io.hpp"
#include <cstring>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <functional>
#include <vector>
#include <cmath>
using Bytes=std::vector<unsigned char>;
void u(Bytes& b,std::uint64_t v,unsigned n=8) { for(unsigned i=0;i<n;++i) b.push_back(static_cast<unsigned char>(v>>(8*i))); }
void d(Bytes& b,double v) { std::uint64_t z; std::memcpy(&z,&v,8); u(b,z); }
int main(int argc,char** argv) {
    if(argc==3) {
        const auto f=roi::read_particle_file(argv[1]);
        Bytes records;
        for(const auto& p:f.snapshot.particles) {
            for(double v:p.position_m)d(records,v);
            for(double v:p.momentum_kg_m_s)d(records,v);
            d(records,*p.weight);
        }
        std::ofstream out(argv[2],std::ios::binary);
        out.write(reinterpret_cast<const char*>(records.data()),static_cast<std::streamsize>(records.size()));
        if(!out)return 2;
        std::cout<<"readback records="<<f.snapshot.particles.size()<<" iteration="<<f.iteration<<"\n";
        return 0;
    }
    const auto path=std::filesystem::temp_directory_path()/"roi-particle-known-bytes.bin";
    auto put=[&](const Bytes& b){std::ofstream o(path,std::ios::binary); o.write(reinterpret_cast<const char*>(b.data()),static_cast<std::streamsize>(b.size()));};
    Bytes b={'R','O','I','P','A','R','T','1'}; u(b,1,4);u(b,1,4);u(b,1);u(b,42);d(b,1e-12);
    for(int i=0;i<3;++i)u(b,2);
    for(int i=0;i<3;++i)d(b,-1e-6);
    for(int i=0;i<3;++i)d(b,1e-6);
    u(b,9,4); for(char c:std::string("electrons"))b.push_back(static_cast<unsigned char>(c));
    for(double v:{0.,-0.5e-6,0.5e-6,1e-22,-2e-22,0.,123.})d(b,v);
    put(b);auto f=roi::read_particle_file(path);
    if(f.iteration!=42 || f.shape[2]!=2 || f.snapshot.particles.size()!=1 || f.snapshot.particles[0].momentum_kg_m_s[1]!=-2e-22 || *f.snapshot.particles[0].weight!=123. || f.snapshot.particles[0].position_m[2]!=0.5e-6) return 1;
    unsigned rejected=0;
    auto reject=[&](Bytes x) {put(x);try{(void)roi::read_particle_file(path);}catch(const std::invalid_argument&){++rejected;return;}throw std::runtime_error("malformed file accepted");};
    for(std::size_t n=0;n<b.size();++n) reject(Bytes(b.begin(),b.begin()+static_cast<std::ptrdiff_t>(n)));
    auto x=b; x.push_back(0);reject(x);x=b;x[0]='X';reject(x);x=b;x[8]=2;reject(x);
    x=b; for(int i=16;i<24;++i)x[static_cast<std::size_t>(i)]=255;reject(x);
    x=b; x[12]=0;reject(x);x=b; x[112]=255;x[113]=255;reject(x);
    x=b; x[116]=0;reject(x);x=b; // negative weight, written independently in little endian
    x.resize(x.size()-8);d(x,-1.);reject(x);
    x=b;x.resize(x.size()-8);d(x,std::numeric_limits<double>::infinity());reject(x);
    auto replace_double=[&](std::size_t offset,double value) {
        Bytes raw;d(raw,value);x=b;std::copy(raw.begin(),raw.end(),x.begin()+static_cast<std::ptrdiff_t>(offset));reject(x);
    };
    x=b;x[40]=0;reject(x); // zero shape, rejected by the Grid contract
    x=b;for(int i=40;i<48;++i)x[static_cast<std::size_t>(i)]=255;reject(x);
    replace_double(32,-1.); // time
    replace_double(32,std::numeric_limits<double>::quiet_NaN());
    replace_double(64,1e-6); // non-increasing physical bounds
    replace_double(88,std::numeric_limits<double>::infinity());
    replace_double(125,1e-6); // exact global upper position is outside
    replace_double(149,std::numeric_limits<double>::quiet_NaN()); // physical momentum
    std::filesystem::remove(path);std::cout<<"known-byte roundtrip and "<<rejected<<" malformed/truncated cases passed\n";
}
