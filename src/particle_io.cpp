#include "roi/particle_io.hpp"
#include <cmath>
#include <cstring>
#include <fstream>
#include <set>
#include <stdexcept>
namespace roi {
namespace {
[[noreturn]] void bad(const char* m) { throw std::invalid_argument(m); }
struct Reader {
    std::ifstream in;
    std::uint64_t remaining;
    explicit Reader(const std::filesystem::path& p):in(p,std::ios::binary),remaining(std::filesystem::file_size(p)) {
        if (!in) bad("cannot open particle file");
    }
    void bytes(char* p,std::size_t n) {
        if(n>remaining) bad("truncated particle file");
        if(!in.read(p,static_cast<std::streamsize>(n))) bad("particle file read failed");
        remaining-=n;
    }
    std::uint64_t u(unsigned n) {
        unsigned char b[8]{}; bytes(reinterpret_cast<char*>(b),n);
        std::uint64_t v=0; for(unsigned i=0;i<n;++i) v|=std::uint64_t(b[i])<<(8*i); return v;
    }
    double d() {
        static_assert(sizeof(double)==8 && std::numeric_limits<double>::is_iec559);
        auto bits=u(8); double v; std::memcpy(&v,&bits,8);
        if(!std::isfinite(v)) bad("nonfinite particle file value");
        return v;
    }
};
}
ParticleFile read_particle_file(const std::filesystem::path& path) {
    Reader r(path); char magic[8]; r.bytes(magic,8);
    if(std::memcmp(magic,"ROIPART1",8)!=0 || r.u(4)!=1) bad("unsupported particle format/version");
    const auto ns=r.u(4), n=r.u(8);
    if(ns==0 || ns>1024) bad("invalid selected species count");
    ParticleFile f; f.iteration=r.u(8); f.time_s=r.d();
    if(f.time_s<0) bad("negative time");
    for(auto& v:f.shape) { auto u=r.u(8); if(u>std::numeric_limits<std::size_t>::max()) bad("shape capacity"); v=static_cast<std::size_t>(u); }
    for(auto& v:f.lower_m) v=r.d();
    for(auto& v:f.upper_m) v=r.d();
    Grid checked(f.shape,f.lower_m,f.upper_m);
    std::set<std::string> names;
    std::uint64_t name_bytes=0;
    for(std::uint64_t i=0;i<ns;++i) {
        auto len=r.u(4); if(len==0 || len>4096 || (name_bytes+=len)>1048576) bad("invalid species name length");
        std::string s(static_cast<std::size_t>(len),'\0'); r.bytes(s.data(),s.size());
        // v1 names are printable ASCII, a strict portable subset of UTF-8.
        for(unsigned char c:s) if(c<33 || c>126) bad("invalid species name");
        if(!names.insert(s).second) bad("duplicate species");
        f.snapshot.selected_electron_species.push_back(std::move(s));
    }
    if(n>std::numeric_limits<std::size_t>::max()/sizeof(Particle) || n>r.remaining/56 || r.remaining!=n*56) bad("particle count/length mismatch");
    f.snapshot.particles.resize(static_cast<std::size_t>(n));
    for(auto& p:f.snapshot.particles) {
        for(auto& v:p.position_m) v=r.d();
        for(auto& v:p.momentum_kg_m_s) v=r.d();
        p.weight=r.d(); if(*p.weight<0) bad("negative particle weight");
        (void)checked.locate(p.position_m);
    }
    if(r.remaining) bad("trailing particle bytes");
    return f;
}
}
