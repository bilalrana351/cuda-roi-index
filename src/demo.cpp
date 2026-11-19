#include "roi/fixtures.hpp"
#include <exception>
#include <iostream>
int main(int argc, char**) {
    if (argc != 1) { std::cerr << "Usage: roi_demo (deterministic built-in fixtures)\n"; return 2; }
    try {
        for (const auto& sequence : roi::topology_fixtures()) {
            std::cout << sequence.name << " grid=" << sequence.grid.shape()[0] << 'x'
                      << sequence.grid.shape()[1] << 'x' << sequence.grid.shape()[2] << '\n';
            std::uint64_t version = 0;
            for (const auto& frame : sequence.frames) {
                auto index = roi::rebuild_mask(sequence.grid, frame.mask, version++);
                std::cout << "  " << frame.name << ": components=" << index.components.size() << '\n';
                for (const auto& c : index.components)
                    std::cout << "    label=" << c.label << " blocks=" << c.block_count
                              << " aabb=[" << c.lower_m[0] << ',' << c.lower_m[1] << ',' << c.lower_m[2]
                              << "; " << c.upper_m[0] << ',' << c.upper_m[1] << ',' << c.upper_m[2]
                              << ") centroid=(" << c.centroid_m[0] << ',' << c.centroid_m[1]
                              << ',' << c.centroid_m[2] << ") particles=unavailable\n";
            }
        }
        const roi::Grid grid({2,1,1}, {0,0,0}, {2,1,1});
        const roi::RoiConfig config{0.0, 0.5, 2};
        const double mc = roi::electron_mass_kg * roi::speed_of_light_m_s;
        const roi::ParticleSnapshot snapshot{{"synthetic_electrons"}, {
            {{0.25,0.5,0.5},{mc,0,0},100.0}, {{0.75,0.5,0.5},{0,0,0},1.0},
            {{1.5,0.5,0.5},{0,0,0},std::nullopt}}};
        const auto index = roi::rebuild_particles(grid,config,snapshot);
        std::cout << "normalized particle demo: E0_J=0 alpha=0.5 Nmin=2 selected_species=synthetic_electrons"
                  << " counting=unweighted components=" << index.components.size()
                  << " active_component_total=" << index.components.at(0).particles->total
                  << " high=" << index.components.at(0).particles->high << '\n';
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
