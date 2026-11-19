#pragma once
#include "roi/reference.hpp"
#include <filesystem>
namespace roi {
// ROIPART1 v1: explicitly little endian, IEEE binary64, selected physical electrons.
struct ParticleFile {
    std::array<std::size_t,3> shape;
    Vec3 lower_m, upper_m;
    std::uint64_t iteration;
    double time_s;
    ParticleSnapshot snapshot;
};
ParticleFile read_particle_file(const std::filesystem::path&);
}
