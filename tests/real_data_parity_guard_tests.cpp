// Exercise the actual private comparator without changing the production CLI.
// Compile with -ffunction-sections -fdata-sections -Wl,--gc-sections so the
// unused renamed CLI (and its CPU/CUDA dependencies) is discarded at link time.
// -Wno-return-type accounts for the renamed main losing its implicit return 0.
// Override the include only to demonstrate failure against a recorded old source.
#ifndef ROI_REAL_DATA_PARITY_SOURCE
#define ROI_REAL_DATA_PARITY_SOURCE "../src/real_data.cpp"
#endif
#define main roi_real_data_unused_main
#include ROI_REAL_DATA_PARITY_SOURCE
#undef main

namespace {
roi::Index fixture() {
    roi::Component c{};
    c.label=0;c.block_count=1;c.snapshot_version=42;c.particles=roi::Counts{8,5};
    c.lower_m={-30e-6,-20e-6,-56e-6};
    c.upper_m={30e-6,20e-6,142e-6};
    c.centroid_m={1e-6,-2e-6,40e-6};
    return {{1},{0},{c}};
}
}

int main() {
    try {
        unsigned passed=0,rejected=0;
        auto accept=[&](const roi::Index& a,const roi::Index& b) {
            same(a,b);++passed;
        };
        auto reject=[&](const roi::Index& a,const roi::Index& b,const char* message) {
            try {same(a,b);} catch(const std::runtime_error&) {++rejected;return;}
            throw std::runtime_error(message);
        };
        const auto reference=fixture();
        accept(reference,reference);
        accept(roi::Index{},roi::Index{});
        for(unsigned axis=0;axis<3;++axis) {
            const auto& c=reference.components[0];
            const double tolerance=1e-18+2e-11*std::max(std::abs(c.lower_m[axis]),std::abs(c.upper_m[axis]));
            for(double direction:{-1.0,1.0}) {
                auto near=reference;near.components[0].centroid_m[axis]+=direction*0.5*tolerance;
                accept(reference,near);accept(near,reference);
                auto far=reference;far.components[0].centroid_m[axis]+=direction*2*tolerance;
                reject(reference,far,"out-of-tolerance centroid accepted");
                reject(far,reference,"out-of-tolerance reference centroid accepted");
            }
        }
        // Every axis of every geometry field: reference only, candidate only,
        // and both equal. Equal infinities expose the old exact-AABB gap too.
        for(auto field:{&roi::Component::lower_m,&roi::Component::upper_m,&roi::Component::centroid_m}) {
            for(unsigned axis=0;axis<3;++axis) {
                for(double bad:{std::numeric_limits<double>::quiet_NaN(),
                                std::numeric_limits<double>::infinity(),
                                -std::numeric_limits<double>::infinity()}) {
                    auto invalid=reference;(invalid.components[0].*field)[axis]=bad;
                    reject(invalid,reference,"non-finite reference geometry accepted");
                    reject(reference,invalid,"non-finite candidate geometry accepted");
                    reject(invalid,invalid,"matching non-finite geometry accepted");
                }
            }
        }
        auto mismatch=[&](auto change) {
            auto candidate=reference;change(candidate);reject(reference,candidate,"exact parity mismatch accepted");
        };
        mismatch([](auto& x){x.mask[0]=0;});
        mismatch([](auto& x){x.labels[0]=1;});
        mismatch([](auto& x){x.components.clear();});
        mismatch([](auto& x){x.components[0].label=1;});
        mismatch([](auto& x){++x.components[0].block_count;});
        mismatch([](auto& x){++x.components[0].snapshot_version;});
        mismatch([](auto& x){++x.components[0].particles->total;});
        mismatch([](auto& x){++x.components[0].particles->high;});
        mismatch([](auto& x){x.components[0].particles.reset();});
        auto no_counts=reference;no_counts.components[0].particles.reset();
        reject(no_counts,reference,"missing reference particle counts accepted");
        for(auto field:{&roi::Component::lower_m,&roi::Component::upper_m}) {
            for(unsigned axis=0;axis<3;++axis) {
                auto candidate=reference;
                auto& value=(candidate.components[0].*field)[axis];
                value=std::nextafter(value,std::numeric_limits<double>::infinity());
                reject(reference,candidate,"one-ULP AABB mismatch accepted");
            }
        }
        std::cout<<"PASS: "<<passed<<" finite equivalent comparisons; "<<rejected
                 <<" invalid/mismatched comparisons rejected (81 NaN/Inf cases)\n";
    } catch(const std::exception& e) {
        std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;
    }
}
