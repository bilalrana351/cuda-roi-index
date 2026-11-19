#include "roi/cuda.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace roi::cuda {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double,std::milli>(b-a).count();
}
void checked(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA: ")+cudaGetErrorString(e));
}
class Events {
    cudaEvent_t begin = nullptr, end = nullptr;
public:
    explicit Events(bool enabled) {
        if (!enabled) return;
        checked(cudaEventCreate(&begin));
        try { checked(cudaEventCreate(&end)); }
        catch (...) { cudaEventDestroy(begin); throw; }
    }
    ~Events() { if (end) cudaEventDestroy(end); if (begin) cudaEventDestroy(begin); }
    void start() { if (begin) checked(cudaEventRecord(begin,0)); }
    void stop() { if (end) checked(cudaEventRecord(end,0)); }
    double interval() const {
        float value = 0;
        if (begin) checked(cudaEventElapsedTime(&value,begin,end));
        return value;
    }
    Events(const Events&) = delete;
    Events& operator=(const Events&) = delete;
};
template<class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(std::size_t n) {
        if (n > std::numeric_limits<std::size_t>::max()/sizeof(T))
            throw std::overflow_error("device buffer size overflow");
        if (n) checked(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));
    }
    ~Buffer() { if (p) cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};
struct PackedParticle { double position[3], momentum[3]; };
static_assert(sizeof(PackedParticle) == 6*sizeof(double));
struct DeviceGrid { unsigned shape[3]; double lower[3], upper[3]; };
// Match libstdc++'s three-argument std::hypot, including sum order. CUDA
// norm3d/hypot(hypot(x,y),z) have different rounding at strict thresholds.
__device__ double norm3(double x, double y, double z) {
    x=fabs(x); y=fabs(y); z=fabs(z);
    const double a = x < y ? (y < z ? z : y) : (x < z ? z : x);
    if (a == 0) return 0;
    x=__ddiv_rn(x,a); y=__ddiv_rn(y,a); z=__ddiv_rn(z,a);
    return __dmul_rn(a,__dsqrt_rn(__dadd_rn(__dadd_rn(__dmul_rn(x,x),__dmul_rn(y,y)),__dmul_rn(z,z))));
}
// sqrt(1+q*q), specialized from the non-FMA glibc 2.39 hypot kernel.
// This helper is derived from GNU C Library e_hypot.c:
// Copyright (C) 2021-2024 Free Software Foundation, Inc.
// SPDX-License-Identifier: LGPL-2.1-or-later
// It is distributed WITHOUT ANY WARRANTY; see third_party/glibc/COPYING.LIB.
// Source and numerical scope: docs/GPU_PARTICLES.md. Other arithmetic deliberately
// avoids implicit FMA contraction, matching the accepted GNU CPU build.
__device__ double gamma(double q) {
    const double a=q>1.0 ? q : 1.0, b=q>1.0 ? 1.0 : q;
    if (b<=a*0x1p-54) return __dadd_rn(a,b);
    double h=__dsqrt_rn(__dadd_rn(__dmul_rn(a,a),__dmul_rn(b,b)));
    double t1,t2;
    if (h<=2.0*b) {
        const double delta=h-b;
        t1=a*(2.0*delta-a);
        t2=(delta-2.0*(a-b))*delta;
    } else {
        const double delta=h-a;
        t1=2.0*delta*(a-2.0*b);
        t2=(4.0*delta-b)*b+delta*delta;
    }
    return h-__ddiv_rn(t1+t2,2.0*h);
}
__device__ double energy(const PackedParticle& p) {
    const double mc = electron_mass_kg*speed_of_light_m_s;
    const double q = __ddiv_rn(norm3(p.momentum[0],p.momentum[1],p.momentum[2]),mc);
    return __dmul_rn(__dmul_rn(q,(electron_mass_kg*speed_of_light_m_s*speed_of_light_m_s)),
                     __ddiv_rn(q,__dadd_rn(gamma(q),1.0)));
}
__global__ void bin(std::size_t count, const PackedParticle* particles, DeviceGrid g,
                    double threshold, Counts* counts, unsigned* invalid) {
    // Grid-stride loop bounds the launch even for very large snapshots.
    for (std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
         i<count; i+=static_cast<std::size_t>(gridDim.x)*blockDim.x) {
        const auto p=particles[i];
        unsigned xyz[3]{};
        bool valid=true;
        for (int a=0;a<3;++a) {
            const double v=p.position[a];
            if (!isfinite(v) || v<g.lower[a] || v>=g.upper[a] || !isfinite(p.momentum[a])) {
                valid=false; break;
            }
            unsigned lo=0,hi=g.shape[a];
            while (hi-lo>1) {
                const unsigned mid=lo+(hi-lo)/2;
                const double edge=g.lower[a]+(g.upper[a]-g.lower[a])*
                                  (static_cast<double>(mid)/static_cast<double>(g.shape[a]));
                if (v<edge) hi=mid; else lo=mid;
            }
            xyz[a]=lo;
        }
        if (!valid) { atomicOr(invalid,1u); continue; }
        const double e=energy(p);
        if (!isfinite(e)) { atomicOr(invalid,1u); continue; }
        const std::size_t b=xyz[0]+static_cast<std::size_t>(g.shape[0])*
                                  (xyz[1]+static_cast<std::size_t>(g.shape[1])*xyz[2]);
        // CUDA's 64-bit atomicAdd takes unsigned long long, while uint64_t can
        // be unsigned long on LP64. Both represent the same aligned 64-bit word.
        static_assert(sizeof(unsigned long long)==sizeof(std::uint64_t));
        const auto previous=atomicAdd(reinterpret_cast<unsigned long long*>(&counts[b].total),1ull);
        if (previous>=max_block_count) atomicOr(invalid,2u);
        if (e>threshold) atomicAdd(reinterpret_cast<unsigned long long*>(&counts[b].high),1ull);
    }
}
} // namespace
std::vector<Counts> summarize_particles(const Grid& g, const RoiConfig& c,
                                      const ParticleSnapshot& s, ParticleTelemetry* telemetry) {
    const auto start=Clock::now();
    if (telemetry) *telemetry={};
    ParticleTelemetry t;
    c.validate();
    if (g.size()>std::numeric_limits<unsigned>::max())
        throw std::invalid_argument("CUDA grid exceeds uint32 ID capacity");
    if (s.selected_electron_species.empty())
        throw std::invalid_argument("electron species selection must be explicit");
    std::unordered_set<std::string> names;
    for (const auto& name:s.selected_electron_species)
        if (name.empty() || !names.insert(name).second)
            throw std::invalid_argument("empty/duplicate selected species");
    std::vector<PackedParticle> packed(s.particles.size());
    for (std::size_t i=0;i<s.particles.size();++i) {
        const auto& p=s.particles[i];
        if (p.weight && (!std::isfinite(*p.weight) || *p.weight<0))
            throw std::invalid_argument("invalid particle weight");
        for (std::size_t a=0;a<3;++a) {
            packed[i].position[a]=p.position_m[a];
            packed[i].momentum[a]=p.momentum_kg_m_s[a];
        }
    }
    std::vector<Counts> result(g.size());
    DeviceGrid grid{};
    const auto lo=g.lower(0),hi=g.upper(g.size()-1);
    for (std::size_t a=0;a<3;++a) {
        grid.shape[a]=static_cast<unsigned>(g.shape()[a]);
        grid.lower[a]=lo[a]; grid.upper[a]=hi[a];
    }
    const auto pipeline_start=Clock::now();
    if (!packed.empty()) {
        const auto event_start=Clock::now();
        Events events(telemetry != nullptr);
        const auto allocation_start=Clock::now();
        if (telemetry) t.cuda_event_setup_ms=elapsed(event_start,allocation_start);
        Buffer<PackedParticle> particles(packed.size());
        Buffer<Counts> counts(g.size()); Buffer<unsigned> invalid(1);
        if (telemetry) {
            t.device_allocation_ms=elapsed(allocation_start,Clock::now());
            t.summary_device_peak_bytes=packed.size()*sizeof(PackedParticle)+g.size()*sizeof(Counts)+sizeof(unsigned);
        }
        checked(cudaMemcpy(particles.p,packed.data(),packed.size()*sizeof(PackedParticle),cudaMemcpyHostToDevice));
        checked(cudaMemset(counts.p,0,g.size()*sizeof(Counts)));
        checked(cudaMemset(invalid.p,0,sizeof(unsigned)));
        const unsigned blocks=static_cast<unsigned>(std::min<std::size_t>(65535,(packed.size()-1)/256+1));
        events.start();
        bin<<<blocks,256>>>(packed.size(),particles.p,grid,c.energy_threshold_J,counts.p,invalid.p);
        checked(cudaGetLastError());
        events.stop();
        unsigned error=0;
        checked(cudaMemcpy(&error,invalid.p,sizeof(error),cudaMemcpyDeviceToHost));
        if (error & 1u) throw std::invalid_argument("particle outside half-open domain, nonfinite momentum, or unsupported energy");
        if (error & 2u) throw std::invalid_argument("per-block count exceeds supported range");
        checked(cudaMemcpy(result.data(),counts.p,g.size()*sizeof(Counts),cudaMemcpyDeviceToHost));
        checked(cudaDeviceSynchronize());
        if (telemetry) {
            t.bin_energy_count_stream_ms=events.interval();
            t.error_d2h_bytes=sizeof(error);
            t.summary_memset_bytes=g.size()*sizeof(Counts)+sizeof(unsigned);
        }
    }
    const auto end=Clock::now();
    if (telemetry) {
        t.end_to_end_ms=elapsed(start,end);
        t.host_validation_pack_ms=elapsed(start,pipeline_start);
        t.particle_pipeline_ms=elapsed(pipeline_start,end);
        t.particle_h2d_bytes=packed.size()*sizeof(PackedParticle);
        t.counts_d2h_bytes=packed.empty() ? 0 : g.size()*sizeof(Counts);
        t.device_peak_bytes=t.summary_device_peak_bytes;
        t.summary_total_h2d_bytes=t.particle_h2d_bytes;
        t.summary_total_d2h_bytes=t.counts_d2h_bytes+t.error_d2h_bytes;
        t.total_h2d_bytes=t.summary_total_h2d_bytes;
        t.total_d2h_bytes=t.summary_total_d2h_bytes;
        t.memset_bytes=t.summary_memset_bytes;
        t.host_packed_bytes=packed.size()*sizeof(PackedParticle);
        t.host_counts_output_bytes=result.size()*sizeof(Counts);
        *telemetry=t;
    }
    return result;
}
Index rebuild_particles(const Grid& g, const RoiConfig& c, const ParticleSnapshot& s,
                        std::uint64_t version, ParticleTelemetry* telemetry) {
    const auto start=Clock::now();
    if (telemetry) *telemetry={};
    ParticleTelemetry t;
    Index result;
    {
        const auto counts=summarize_particles(g,c,s,telemetry ? &t : nullptr);
        result=rebuild_summaries(g,c,counts,version,telemetry ? &t.reconstruction : nullptr);
    }
    t.reconstruction_counts_h2d_bytes=g.size()*sizeof(Counts);
    t.device_peak_bytes=std::max(t.summary_device_peak_bytes,t.reconstruction.device_peak_bytes);
    t.total_h2d_bytes=t.summary_total_h2d_bytes+t.reconstruction.total_h2d_bytes;
    t.total_d2h_bytes=t.summary_total_d2h_bytes+t.reconstruction.total_d2h_bytes;
    t.memset_bytes=t.summary_memset_bytes+t.reconstruction.memset_bytes;
    t.end_to_end_ms=elapsed(start,Clock::now());
    if (telemetry) *telemetry=t;
    return result;
}
} // namespace roi::cuda
