#include "roi/particle_io.hpp"
#include "roi/queries.hpp"
#include "roi/tracking.hpp"
#include "roi/workloads.hpp"
#ifdef ROI_BENCH_CUDA
#include "roi/cache.hpp"
#include "roi/cuda.hpp"
#include "roi/gpu_queries.hpp"
#include "roi/incremental.hpp"
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace {
using namespace roi;
using namespace roi::bench;
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point a) {
    return std::chrono::duration<double, std::milli>(Clock::now() - a).count();
}
template <class F> double timed(F &&f) {
    auto t = Clock::now();
    f();
    return elapsed(t);
}
std::string quoted(const std::string &s) {
    std::ostringstream o;
    o << '"';
    for (unsigned char c : s) {
        if (c == '"' || c == '\\')
            o << '\\' << c;
        else if (c < 32)
            o << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<unsigned>(c)
              << std::dec;
        else
            o << c;
    }
    o << '"';
    return o.str();
}
struct Row {
    inline static std::size_t emitted = 0;
    std::map<std::string, std::string> fields;
    void str(const std::string &k, const std::string &v) {
        fields[k] = quoted(v);
    }
    template <class T> void num(const std::string &k, T v) {
        std::ostringstream o;
        o << std::setprecision(17) << v;
        fields[k] = o.str();
    }
    void boolean(const std::string &k, bool v) {
        fields[k] = v ? "true" : "false";
    }
    void write() const {
        ++emitted;
        std::cout << '{';
        bool comma = false;
        for (auto &p : fields) {
            if (comma)
                std::cout << ',';
            comma = true;
            std::cout << quoted(p.first) << ':' << p.second;
        }
        std::cout << "}\n" << std::flush;
    }
};
struct Options {
    std::string command, variant = "cpu", geometry = "controlled", experiment = "manual",
                         source = "unrecorded", dataset = "synthetic", tag = "concurrent-smoke",
                         threshold_file, series, input, cache_state = "cold", trace = "hot";
    std::size_t grid = 128, frames = 100, repeats = 3, warmup = 1, particles = 1000000, page = 8,
                requests = 64, query_frame = 0;
    bool query_frame_explicit = false;
    std::uint64_t seed = 20261108, pilot_seed = 940721;
    double occupancy = .2, delta = .001, threshold = .25, budget = .05;
    RoiConfig roi{};
    bool energy_explicit = false;
    bool localized = false, one_slot = false, frames_explicit = false;
};
std::size_t integer(const std::string &s) {
    if (s.empty() || s.front() == '-')
        throw std::invalid_argument("expected unsigned integer");
    std::size_t n = 0;
    auto v = std::stoull(s, &n);
    if (n != s.size() || v > std::numeric_limits<std::size_t>::max())
        throw std::invalid_argument("invalid integer");
    return static_cast<std::size_t>(v);
}
double number(const std::string &s) {
    std::size_t n = 0;
    auto v = std::stod(s, &n);
    if (n != s.size() || !std::isfinite(v))
        throw std::invalid_argument("invalid finite number");
    return v;
}
Options parse(int argc, char **argv) {
    if (argc < 2)
        throw std::invalid_argument(
            "usage: roi_benchmark construction|sequence|calibrate|cache|queries|temporal|particles|real "
            "[--key value]; see docs/BENCHMARKS.md");
    Options a;
    a.command = argv[1];
    for (int i = 2; i < argc; ++i) {
        std::string k = argv[i];
        if (k == "--localized") {
            a.localized = true;
            continue;
        }
        if (k == "--one-slot") {
            a.one_slot = true;
            continue;
        }
        if (i + 1 == argc)
            throw std::invalid_argument("missing option value");
        std::string v = argv[++i];
        if (k == "--variant")
            a.variant = v;
        else if (k == "--case")
            a.geometry = v;
        else if (k == "--id")
            a.experiment = v;
        else if (k == "--source-sha256")
            a.source = v;
        else if (k == "--dataset-sha256")
            a.dataset = v;
        else if (k == "--tag")
            a.tag = v;
        else if (k == "--threshold-file")
            a.threshold_file = v;
        else if (k == "--series")
            a.series = v;
        else if (k == "--frame-index") {
            a.query_frame = integer(v);
            a.query_frame_explicit = true;
        } else if (k == "--input")
            a.input = v;
        else if (k == "--cache-state")
            a.cache_state = v;
        else if (k == "--trace")
            a.trace = v;
        else if (k == "--energy-J") {
            a.roi.energy_threshold_J = number(v);
            a.energy_explicit = true;
        } else if (k == "--alpha")
            a.roi.alpha = number(v);
        else if (k == "--nmin")
            a.roi.minimum_count = integer(v);
        else if (k == "--grid")
            a.grid = integer(v);
        else if (k == "--frames") {
            a.frames = integer(v);
            a.frames_explicit = true;
        } else if (k == "--repeats")
            a.repeats = integer(v);
        else if (k == "--warmup")
            a.warmup = integer(v);
        else if (k == "--particles")
            a.particles = integer(v);
        else if (k == "--page")
            a.page = integer(v);
        else if (k == "--requests")
            a.requests = integer(v);
        else if (k == "--seed")
            a.seed = integer(v);
        else if (k == "--pilot-seed")
            a.pilot_seed = integer(v);
        else if (k == "--occupancy")
            a.occupancy = number(v);
        else if (k == "--delta")
            a.delta = number(v);
        else if (k == "--threshold")
            a.threshold = number(v);
        else if (k == "--budget")
            a.budget = number(v);
        else
            throw std::invalid_argument("unknown option: " + k);
    }
    if (!a.grid || !a.frames || !a.repeats || !a.page || a.threshold < 0 || a.threshold > 1 ||
        a.budget <= 0 || a.budget > 1)
        throw std::invalid_argument("invalid positive size or fraction");
    if (a.tag != "concurrent-smoke" && a.tag != "exclusive-campaign")
        throw std::invalid_argument("tag must explicitly identify timing context");
    if (a.cache_state != "cold" && a.cache_state != "warm")
        throw std::invalid_argument("cache-state must be cold or warm");
    a.roi.validate();
    return a;
}
std::uint64_t read_u64(std::istream &in) {
    std::uint64_t v = 0;
    for (unsigned i = 0; i < 8; ++i) {
        auto c = in.get();
        if (c == EOF)
            throw std::runtime_error("truncated counts");
        v |= static_cast<std::uint64_t>(static_cast<unsigned char>(c)) << (8 * i);
    }
    return v;
}
std::vector<Counts> read_counts(const std::filesystem::path &path, std::size_t n) {
    if (n > (std::numeric_limits<std::uint64_t>::max() - 16) / 16 ||
        std::filesystem::file_size(path) != 16 + 16 * n)
        throw std::runtime_error("count file exact length mismatch");
    std::ifstream in(path, std::ios::binary);
    char magic[8];
    in.read(magic, 8);
    if (std::string(magic, 8) != "ROICNT01" || read_u64(in) != n)
        throw std::runtime_error("unsupported count file");
    std::vector<Counts> out(n);
    for (auto &c : out) {
        c.total = read_u64(in);
        c.high = read_u64(in);
    }
    return out;
}
struct SeriesItem {
    std::uint64_t iteration = 0;
    double time = 0;
    std::string hash, source, path;
};
struct SeriesSpec {
    std::array<std::size_t, 3> shape{};
    Vec3 lo{}, hi{};
    RoiConfig cfg;
    std::vector<SeriesItem> items;
};
SeriesSpec read_series(const std::string &path) {
    std::ifstream in(path);
    SeriesSpec s;
    std::string magic;
    unsigned version = 0;
    if (!(in >> magic >> version) || magic != "ROI_SUMMARY_SERIES" || version != 1)
        throw std::invalid_argument("invalid summary series header");
    for (auto &n : s.shape)
        in >> n;
    for (auto &x : s.lo)
        in >> x;
    for (auto &x : s.hi)
        in >> x;
    if (!(in >> s.cfg.energy_threshold_J >> s.cfg.alpha >> s.cfg.minimum_count))
        throw std::invalid_argument("truncated series metadata");
    s.cfg.validate();
    Grid checked(s.shape, s.lo, s.hi);
    (void)checked;
    std::string line;
    std::getline(in, line);
    while (std::getline(in, line)) {
        if (line.empty())
            continue;
        std::istringstream record(line);
        SeriesItem item;
        std::string extra;
        if (!(record >> item.iteration >> item.time >> item.hash >> item.source >> std::quoted(item.path)) ||
            (record >> extra))
            throw std::invalid_argument("malformed summary frame row");
        if (!std::isfinite(item.time) || item.time < 0 || item.hash.size() != 64 ||
            item.source.size() != 64 ||
            (!s.items.empty() &&
             (item.iteration <= s.items.back().iteration || item.time <= s.items.back().time)))
            throw std::invalid_argument("invalid or unordered summary provenance");
        s.items.push_back(item);
    }
    if (!in.eof() || s.items.empty())
        throw std::invalid_argument("malformed or empty summary series");
    return s;
}
Grid grid(const Options &a) {
    if (!a.series.empty()) {
        auto s = read_series(a.series);
        return Grid(s.shape, s.lo, s.hi);
    }
    return Grid({a.grid, a.grid, a.grid}, {-2e-6, -1e-6, 3e-6}, {6e-6, 5e-6, 15e-6});
}
WorkloadConfig config(const Options &a) {
    auto c = WorkloadConfig{a.geometry, a.seed, a.occupancy, a.delta, a.localized, a.roi};
    if (!a.series.empty())
        c.roi = read_series(a.series).cfg;
    return c;
}
class InputStream {
    Grid grid_;
    Options options_;
    std::unique_ptr<Workload> synthetic_;
    SeriesSpec series_;
    Mask previous_;
    std::size_t position_ = 0;

  public:
    InputStream(const Grid &g, const Options &a) : grid_(g), options_(a) {
        if (a.series.empty())
            synthetic_ = std::make_unique<Workload>(g, config(a));
        else
            series_ = read_series(a.series);
    }
    Frame next() {
        if (synthetic_)
            return synthetic_->next();
        if (position_ >= series_.items.size())
            throw std::out_of_range("requested more frames than complete summary series");
        const auto &item = series_.items[position_++];
        auto counts =
            read_counts(std::filesystem::path(options_.series).parent_path() / item.path, grid_.size());
        auto mask = classify(grid_, series_.cfg, counts);
        auto f = describe_frame(std::move(mask), std::move(counts), previous_, item.iteration);
        previous_ = f.mask;
        return f;
    }
};
Row base(const Options &a, const Grid &g, std::size_t r, std::size_t f,
         const std::string &kind = "measurement") {
    Row row;
    row.str("schema", "roi-benchmark-v1");
    row.str("kind", kind);
    row.str("experiment_id", a.experiment);
    row.str("command", a.command);
    row.boolean("warmup_trace",
                a.experiment.size() >= 7 && a.experiment.substr(a.experiment.size() - 7) == "-warmup");
    row.str("variant", a.variant);
    row.str("case", a.geometry);
    row.str("generator", generator_version);
    row.str("source_sha256", a.source);
    row.str("dataset_sha256", a.dataset);
    row.str("timing_context", a.tag);
    row.boolean("performance_sample", a.tag == "exclusive-campaign");
    row.num("seed", a.seed);
    row.num("repeat", r);
    row.num("frame", f);
    row.num("nx", g.shape()[0]);
    row.num("ny", g.shape()[1]);
    row.num("nz", g.shape()[2]);
    row.num("blocks", g.size());
    row.num("target_occupancy", a.occupancy);
    row.num("target_delta", a.delta);
    auto roi_config = config(a).roi;
    row.num("E0_J", roi_config.energy_threshold_J);
    row.num("alpha", roi_config.alpha);
    row.num("Nmin", roi_config.minimum_count);
    row.boolean("controlled_rates", a.geometry == "controlled" && a.series.empty());
    row.boolean("localized", a.localized);
    row.boolean("periodic", false);
    row.str("output_contract", "complete host mask/canonical labels/directory; SI geometry");
    row.str("timing_contract",
            "steady_clock caller around synchronized API; generation and CPU oracle outside");
    if (!a.series.empty()) {
        auto spec = read_series(a.series);
        if (f < spec.items.size()) {
            const auto &item = spec.items[f];
            row.str("summary_sha256", item.hash);
            row.str("particle_source_sha256", item.source);
            row.num("iteration", item.iteration);
            row.num("time_s", item.time);
        }
        row.str("input_contract",
                "complete canonical C++ summaries on fixed SI lattice; SHA256 verified by campaign");
    }
    row.boolean("performance_sample",
                a.tag == "exclusive-campaign" && a.experiment.find("-warmup") == std::string::npos &&
                    (kind == "measurement" || kind == "page_read" || kind == "temporal_cpu" ||
                     kind == "temporal_gpu" || kind == "temporal_overlap" || kind == "temporal_assembly" ||
                     kind == "descendants"));
    row.num("warmup_calls", a.warmup);
    row.str("allocation_policy",
            "per API; B3 retained instance buffers; B4 fixed page slots; query scratch per call");
    return row;
}
void frame_fields(Row &row, const Frame &f, double gen) {
    row.num("active_blocks", f.active);
    row.num("occupancy", f.occupancy);
    row.num("delta", f.delta);
    row.num("activations", f.activated);
    row.num("deletions", f.deactivated);
    row.str("input_fnv1a64", f.checksum);
    row.num("generation_ms", gen);
}
void verify(Row &row, const std::function<void()> &f) {
    auto start = Clock::now();
    try {
        f();
        row.boolean("correct", true);
        row.boolean("valid", true);
        row.num("validation_ms", elapsed(start));
        row.write();
    } catch (const std::exception &e) {
        row.boolean("correct", false);
        row.boolean("valid", false);
        row.str("failure", e.what());
        row.num("validation_ms", elapsed(start));
        row.write();
        throw;
    }
}
[[maybe_unused]] void counts_same(const std::vector<Counts> &a, const std::vector<Counts> &b) {
    if (a.size() != b.size())
        throw std::runtime_error("summary length mismatch");
    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i].total != b[i].total || a[i].high != b[i].high)
            throw std::runtime_error("exact per-block counts mismatch at " + std::to_string(i));
}
#ifdef ROI_BENCH_CUDA
template <class T, class = void> struct ExtendedTelemetry : std::false_type {};
template <class T>
struct ExtendedTelemetry<T, std::void_t<decltype(std::declval<T>().device_peak_bytes)>> : std::true_type {};
template <class T> void baseline_telemetry(Row &r, const T &t) {
    r.num("api_ms", t.end_to_end_ms);
    r.num("gpu_pipeline_wall_ms", t.gpu_pipeline_ms);
    r.num("host_assembly_ms", t.host_assembly_ms);
    if constexpr (ExtendedTelemetry<T>::value) {
#define B(field) r.num(#field, t.field)
        B(host_validation_prepare_ms);
        B(device_allocation_ms);
        B(cuda_event_setup_ms);
        B(initialize_stream_ms);
        B(connectivity_stream_ms);
        B(sort_geometry_reduce_stream_ms);
        B(device_index_bytes);
        B(device_working_bytes);
        B(device_scratch_bytes);
        B(device_peak_bytes);
        B(persistent_device_bytes);
        B(cub_sort_scratch_bytes);
        B(cub_reduce_scratch_bytes);
        B(mask_h2d_bytes);
        B(counts_h2d_bytes);
        B(run_count_d2h_bytes);
        B(mask_d2h_bytes);
        B(labels_d2h_bytes);
        B(unique_roots_d2h_bytes);
        B(aggregates_d2h_bytes);
        B(total_h2d_bytes);
        B(total_d2h_bytes);
        B(memset_bytes);
        B(host_output_payload_bytes);
#undef B
        r.num("h2d_bytes", t.total_h2d_bytes);
        r.num("d2h_bytes", t.total_d2h_bytes);
        r.num("peak_device_bytes", t.device_peak_bytes);
        r.num("scratch_bytes", t.device_scratch_bytes);
        r.boolean("extended_telemetry", true);
        r.str("traffic_contract", "explicit producer transfer/requested-allocation counters; stateless B2; "
                                  "stream intervals overlap wall phases");
    } else {
        r.boolean("extended_telemetry", false);
        r.str("traffic_contract",
              "legacy B2 public API lacks transfer/peak counters; null rather than inferred values");
        r.fields["h2d_bytes"] = "null";
        r.fields["d2h_bytes"] = "null";
        r.fields["peak_device_bytes"] = "null";
    }
}
void telemetry(Row &r, const cuda::Telemetry &t) {
    baseline_telemetry(r, t);
}
template <class T> void particle_extended(Row &r, const T &t) {
    if constexpr (ExtendedTelemetry<T>::value) {
        r.num("reconstruction_h2d_bytes", t.reconstruction.total_h2d_bytes);
        r.num("reconstruction_d2h_bytes", t.reconstruction.total_d2h_bytes);
        r.num("reconstruction_peak_device_bytes", t.reconstruction.device_peak_bytes);
#define P(field) r.num(#field, t.field)
        P(device_allocation_ms);
        P(cuda_event_setup_ms);
        P(bin_energy_count_stream_ms);
        P(summary_device_peak_bytes);
        P(device_peak_bytes);
        P(persistent_device_bytes);
        P(error_d2h_bytes);
        P(summary_total_h2d_bytes);
        P(summary_total_d2h_bytes);
        P(summary_memset_bytes);
        P(total_h2d_bytes);
        P(total_d2h_bytes);
        P(memset_bytes);
        P(host_packed_bytes);
        P(host_counts_output_bytes);
#undef P
        r.num("h2d_bytes", t.total_h2d_bytes);
        r.num("d2h_bytes", t.total_d2h_bytes);
        r.num("peak_device_bytes", t.device_peak_bytes);
        r.str("traffic_contract",
              "whole particle API totals include error flag and summary D2H/reconstruction H2D roundtrip; "
              "requested peak is max of nonoverlapping stages");
    }
}
void telemetry(Row &r, const cuda::IncrementalTelemetry &t) {
    r.str("path", cuda::incremental_path_name(t.path));
    r.num("threshold", t.repair_fraction_threshold);
    r.num("repair_fraction", t.repair_fraction);
    r.num("repair_blocks", t.repair_blocks);
    r.num("connectivity_blocks", t.connectivity_blocks);
    r.num("affected_old_components", t.affected_old_components);
    r.num("affected_old_blocks", t.affected_old_blocks);
    r.num("reused_components", t.reused_components);
    r.num("repaired_components", t.repaired_components);
    std::ostringstream sizes;
    sizes << '[';
    for (std::size_t i = 0; i < t.affected_old_sizes.size(); ++i) {
        if (i)
            sizes << ',';
        sizes << t.affected_old_sizes[i];
    }
    sizes << ']';
    r.fields["affected_old_sizes"] = sizes.str();
#define I(field) r.num(#field, t.field)
    I(h2d_bytes);
    I(d2h_bytes);
    I(resident_bytes);
    I(scratch_bytes);
    I(peak_device_bytes);
    I(host_directory_bytes);
    I(allocation_wall_ms);
    I(input_wall_ms);
    I(selection_wall_ms);
    I(materialization_wall_ms);
    I(host_metadata_wall_ms);
    I(classification_gpu_ms);
    I(selection_gpu_ms);
    I(connectivity_gpu_ms);
    I(geometry_gpu_ms);
    I(end_to_end_ms);
#undef I
    r.str("adaptive_rule", "repair_blocks / all_grid_blocks > calibrated_threshold; equality repairs");
    r.str("phase_contract", "GPU stream intervals overlap wall stages; do not add");
}
void telemetry(Row &r, const cuda::CacheTelemetry &t) {
#define C(field) r.num(#field, t.field)
    C(references);
    C(hits);
    C(misses);
    C(evictions);
    C(dirty_writebacks);
    C(h2d_bytes);
    C(d2h_bytes);
    C(avoided_payload_h2d_bytes);
    C(changed_pages);
    C(recomputed_pages);
    C(reused_topology_pages);
    C(acquisitions_checked);
    C(peak_persistent_bytes);
    C(host_output_bytes);
    C(host_stitch_scratch_bytes);
    C(host_input_scratch_bytes);
    C(total_ms);
    C(host_scan_ms);
    C(host_schedule_ms);
    C(transfer_wall_ms);
    C(local_gpu_ms);
    C(host_stitch_ms);
    C(host_metadata_ms);
    C(materialization_ms);
#undef C
#define M(field) r.num(#field, t.memory.field)
    M(page_count);
    M(page_cells);
    M(slot_count);
    M(record_bytes);
    M(page_bytes);
    M(logical_payload_bytes);
    M(payload_bytes);
    M(control_bytes);
    M(scratch_bytes);
    M(peak_device_bytes);
    M(host_backing_bytes);
    M(host_control_bytes);
    M(host_page_staging_bytes);
#undef M
    r.str("phase_contract",
          "B4 CPU classification/scan/stitch/metadata; GPU local CCL; scratch page bounded");
}
void telemetry(Row &r, const cuda::QueryTelemetry &t) {
#define Q(field) r.num(#field, t.field)
    Q(wall_ms);
    r.num("api_validation_ms", t.validation_ms);
    Q(upload_ms);
    Q(gpu_ms);
    Q(materialize_ms);
    Q(overlap_ms);
    Q(host_assembly_ms);
    Q(h2d_bytes);
    Q(d2h_bytes);
    Q(resident_bytes);
    Q(scratch_bytes);
    Q(peak_device_bytes);
    Q(examined_blocks);
    Q(directory_entries);
    Q(candidate_components);
    Q(result_count);
#undef Q
    r.str("phase_contract", "GPU stream elapsed overlaps wall; prepared index validation/upload separate; "
                            "host materialized output");
}
#endif
struct Engine {
    const Grid &g;
    Options a;
    double caller_ms = 0;
#ifdef ROI_BENCH_CUDA
    cuda::Telemetry b2t;
    cuda::IncrementalTelemetry b3t;
#endif
#ifdef ROI_BENCH_CUDA
    std::unique_ptr<cuda::IncrementalIndex> incremental;
#endif
    Engine(const Grid &gr, Options op) : g(gr), a(std::move(op)) {
        if (a.variant == "cpu" || a.variant == "b2")
            return;
#ifdef ROI_BENCH_CUDA
        auto mode = cuda::IncrementalMode::repair;
        if (a.variant == "b3-full")
            mode = cuda::IncrementalMode::always_full;
        else if (a.variant == "adaptive")
            mode = cuda::IncrementalMode::adaptive;
        else if (a.variant != "repair")
            throw std::invalid_argument("unknown index variant");
        incremental = std::make_unique<cuda::IncrementalIndex>(g, cuda::IncrementalPolicy{mode, a.threshold});
#else
        throw std::invalid_argument("CUDA variant requested in CPU-only build");
#endif
    }
    Index update(const Frame &f, const RoiConfig &cfg, Row &) {
        Index output;
        caller_ms = timed([&] {
            if (a.variant == "cpu")
                output = rebuild_summaries(g, cfg, f.counts, f.number);
#ifdef ROI_BENCH_CUDA
            else if (a.variant == "b2")
                output = cuda::rebuild_summaries(g, cfg, f.counts, f.number, &b2t);
            else
                output = incremental->update_summaries(cfg, f.counts, f.number, &b3t);
#else
            else
                throw std::invalid_argument("CUDA disabled");
#endif
        });
        return output;
    }
    void record(Row &row) const {
#ifdef ROI_BENCH_CUDA
        if (a.variant == "b2")
            telemetry(row, b2t);
        else if (a.variant != "cpu")
            telemetry(row, b3t);
#endif
        row.num("caller_ms", caller_ms);
        if (a.variant == "cpu")
            row.str("source_contract", "reference CPU allocation/binning/CCL; no GPU residency or transfers");
    }
};
void threshold(Options &a) {
    if (a.variant != "adaptive")
        return;
    if (a.threshold_file.empty())
        throw std::invalid_argument("adaptive requires independent --threshold-file from calibrate");
    std::ifstream f(a.threshold_file);
    if (!(f >> a.threshold) || !std::isfinite(a.threshold) || a.threshold < 0 || a.threshold > 1)
        throw std::invalid_argument("invalid calibrated threshold file");
    if (a.seed >= a.pilot_seed && a.seed - a.pilot_seed < 3)
        throw std::invalid_argument("evaluation seed must differ from pilot seed");
}
void sequences(Options a) {
    threshold(a);
    const auto g = grid(a);
    const auto cfg = config(a);
    // Context/kernel warmup uses a disposable instance; every measured repeat
    // starts with a fresh engine, cold topology and no retained allocations.
    if (a.warmup) {
        Engine warm(g, a);
        InputStream w(g, a);
        for (std::size_t k = 0; k < a.warmup; ++k) {
            Frame f;
            auto generation = timed([&] { f = w.next(); });
            auto row = base(a, g, 0, k, "warmup");
            frame_fields(row, f, generation);
            Index actual;
            auto ms = timed([&] { actual = warm.update(f, cfg.roi, row); });
            row.num("driver_ms", ms);
            warm.record(row);
            verify(row, [&] { require_same(g, rebuild_summaries(g, cfg.roi, f.counts, f.number), actual); });
        }
    }
    for (std::size_t r = 0; r < a.repeats; ++r) {
        auto init_start = Clock::now();
        InputStream w(g, a);
        auto generator_setup = elapsed(init_start);
        std::unique_ptr<Engine> engine;
        auto setup = timed([&] { engine = std::make_unique<Engine>(g, a); });
        for (std::size_t k = 0; k < a.frames; ++k) {
            Frame f;
            auto gen = timed([&] { f = w.next(); });
            auto row = base(a, g, r, k);
            frame_fields(row, f, gen);
            row.num("generator_setup_ms", k ? 0 : generator_setup);
            row.num("setup_ms", k ? 0 : setup);
            row.str("state", k ? "warm-sequence" : "cold-first-frame");
            row.str("threshold_file", a.threshold_file);
            row.num("pilot_seed", a.pilot_seed);
            Index actual;
            try {
                auto wall = timed([&] { actual = engine->update(f, cfg.roi, row); });
                row.num("driver_ms", wall);
                engine->record(row);
            } catch (const std::exception &e) {
                row.boolean("correct", false);
                row.boolean("valid", false);
                row.str("failure", e.what());
                row.write();
                throw;
            }
            row.num("components", actual.components.size());
            row.num("host_output_capacity_bytes", actual.mask.capacity() * sizeof(std::uint8_t) +
                                                      actual.labels.capacity() * sizeof(BlockId) +
                                                      actual.components.capacity() * sizeof(Component));
            verify(row, [&] { require_same(g, rebuild_summaries(g, cfg.roi, f.counts, f.number), actual); });
        }
        auto end = base(a, g, r, a.frames, "teardown");
        end.num("teardown_ms", timed([&] { engine.reset(); }));
        end.write();
    }
}
void construction(Options a) {
    a.frames = 1;
    sequences(a);
}
#ifdef ROI_BENCH_CUDA
void calibrate(Options a) {
    if (a.threshold_file.empty())
        throw std::invalid_argument("calibrate needs --threshold-file output");
    if (a.pilot_seed == a.seed)
        throw std::invalid_argument("pilot and evaluation seeds must differ");
    if (a.frames < 2)
        throw std::invalid_argument("calibration needs at least two frames");
    const auto g = grid(a);
    struct Pair {
        double fraction, full, repair;
    };
    std::vector<Pair> samples;
    for (std::size_t family = 0; family < 3; ++family) {
        Options p = a;
        p.seed = a.pilot_seed + family;
        p.geometry = family == 2 ? "bridge" : "controlled";
        p.delta = family == 0 ? .001 : .10;
        p.variant = "repair";
        WorkloadConfig wc = config(p);
        std::vector<double> full; // Timing candidates in separate engine lifetimes.
        for (auto variant : {std::string("b3-full"), std::string("repair")}) {
            p.variant = variant;
            Engine e(g, p);
            Workload w(g, wc);
            for (std::size_t k = 0; k < a.frames; ++k) {
                Frame f;
                auto generation = timed([&] { f = w.next(); });
                auto row = base(p, g, family, k, "calibration");
                frame_fields(row, f, generation);
                Index result;
                auto ms = timed([&] { result = e.update(f, wc.roi, row); });
                row.num("driver_ms", ms);
                e.record(row);
                verify(row,
                       [&] { require_same(g, rebuild_summaries(g, wc.roi, f.counts, f.number), result); });
                if (variant == "b3-full")
                    full.push_back(e.caller_ms);
                else if (k) {
                    samples.push_back({std::stod(row.fields.at("repair_fraction")), full[k], e.caller_ms});
                }
            }
        }
    }
    double chosen = 1, best = std::numeric_limits<double>::infinity();
    for (double candidate : {0., .001, .005, .01, .025, .05, .10, .20, .40, 1.}) {
        double cost = 0;
        for (auto p : samples)
            cost += p.fraction > candidate ? p.full : p.repair;
        auto r = base(a, g, 0, 0, "calibration_candidate");
        r.num("candidate_threshold", candidate);
        r.num("pilot_predicted_sum_ms", cost);
        r.num("pilot_samples", samples.size());
        r.write();
        if (cost < best) {
            best = cost;
            chosen = candidate;
        }
    }
    std::ofstream out(a.threshold_file);
    out << std::setprecision(17) << chosen << '\n';
    if (!out)
        throw std::runtime_error("threshold write failed");
    auto r = base(a, g, 0, 0, "calibration_rule");
    r.num("chosen_threshold", chosen);
    r.num("pilot_seed", a.pilot_seed);
    r.num("pilot_samples", samples.size());
    r.num("pilot_predicted_sum_ms", best);
    r.str("training_contract", "separate pilot seeds, candidate paired observed costs only on pilot; "
                               "evaluation uses fraction rule before connectivity");
    r.str("limitation", "all-grid fraction cannot exceed occupancy; threshold may offer little benefit; no "
                        "claim until held-out measurements");
    r.write();
}
void cache(Options a) {
    const auto g = grid(a);
    auto wc = config(a);
    if (a.variant != "lru" && a.variant != "activity")
        throw std::invalid_argument("cache variant must be lru or activity");
    if (a.trace != "hot" && a.trace != "stream" && a.trace != "update")
        throw std::invalid_argument("trace must be hot, stream or update");
    cuda::CacheConfig cc{{a.page, a.page, a.page},
                         UINT64_MAX,
                         a.variant == "lru" ? cuda::CachePolicy::lru : cuda::CachePolicy::decayed_activity,
                         64};
    auto full = cuda::CacheIndex::layout(g, cc);
    cc.budget_bytes = a.one_slot ? full.page_bytes + full.control_bytes
                                 : static_cast<std::uint64_t>(std::floor(
                                       static_cast<double>(full.logical_payload_bytes) * a.budget));
    // This command owns ONLY this B4 engine; the CPU oracle never allocates CUDA.
    for (std::size_t rep = 0; rep < a.repeats; ++rep) {
        auto generator_start = Clock::now();
        InputStream w(g, a);
        auto generator_setup = elapsed(generator_start);
        std::unique_ptr<cuda::CacheIndex> engine;
        auto setup = timed([&] { engine = std::make_unique<cuda::CacheIndex>(g, cc); });
        Mask engine_previous;
        Frame first;
        auto first_gen = timed([&] { first = w.next(); });
        auto update = [&](const Frame &f, std::size_t frame, double gen, const std::string &kind) {
            auto row = base(a, g, rep, frame, kind);
            frame_fields(row, f, gen);
            row.num("generator_delta", f.delta);
            if (!engine_previous.empty()) {
                std::size_t activated = 0, deactivated = 0;
                for (std::size_t b = 0; b < f.mask.size(); ++b) {
                    activated += f.mask[b] && !engine_previous[b];
                    deactivated += !f.mask[b] && engine_previous[b];
                }
                row.num("activations", activated);
                row.num("deletions", deactivated);
                row.num("delta",
                        static_cast<double>(activated + deactivated) / static_cast<double>(g.size()));
            }
            row.num("budget_fraction", a.budget);
            row.num("budget_bytes", cc.budget_bytes);
            row.num("decay_interval", cc.decay_interval);
            row.boolean("one_slot", a.one_slot);
            row.str("cache_state", a.cache_state);
            row.str("trace", a.trace);
            row.num("setup_ms", engine->initialized() ? 0 : setup);
            row.num("generator_setup_ms", frame ? 0 : generator_setup);
            cuda::CacheTelemetry t;
            Index actual;
            row.num("caller_ms",
                    timed([&] { actual = engine->update_summaries(wc.roi, f.counts, f.number, &t); }));
            telemetry(row, t);
            row.num("components", actual.components.size());
            row.num("host_output_capacity_bytes", actual.mask.capacity() * sizeof(std::uint8_t) +
                                                      actual.labels.capacity() * sizeof(BlockId) +
                                                      actual.components.capacity() * sizeof(Component));
            engine_previous = f.mask;
            verify(row, [&] {
                require_same(g, rebuild_summaries(g, wc.roi, f.counts, f.number), actual);
                if (t.peak_persistent_bytes > cc.budget_bytes || t.references != t.hits + t.misses)
                    throw std::runtime_error("cache accounting violation");
            });
        };
        // Warm cache runs replay the SAME updates and page reads before the
        // measured sequence; generator resets, policy history/residency remain.
        for (unsigned pass = 0; pass < (a.cache_state == "warm" ? 2u : 1u); ++pass) {
            const bool measured = a.cache_state == "cold" || pass == 1;
            if (pass) {
                w = InputStream(g, a);
                first_gen = timed([&] { first = w.next(); });
            }
            for (std::size_t k = 0; k < a.frames; ++k) {
                Frame f;
                double gen = 0;
                if (k == 0) {
                    f = std::move(first);
                    gen = first_gen;
                } else
                    gen = timed([&] { f = w.next(); });
                update(f, k, gen, measured ? "measurement" : "cache_warmup");
                if (a.trace == "update")
                    continue;
                const auto mem = engine->memory();
                for (std::size_t request = 0; request < a.requests; ++request) {
                    // Repeated hot pages interleaved with streaming pollution; no
                    // future accesses or policy-dependent request order.
                    const auto hot_center = ((g.shape()[0] / 16) +
                                             ((g.shape()[1] / 16) * ((g.shape()[0] + a.page - 1) / a.page)) +
                                             ((g.shape()[2] / 16) * ((g.shape()[0] + a.page - 1) / a.page) *
                                              ((g.shape()[1] + a.page - 1) / a.page))) %
                                            mem.page_count;
                    const auto page =
                        a.trace == "stream"
                            ? (k * a.requests + request) % mem.page_count
                            : (request % 5 < 4
                                   ? (hot_center + request % std::min<std::size_t>(4, mem.page_count)) %
                                         mem.page_count
                                   : (k * a.requests + request) % mem.page_count);
                    auto row = base(a, g, rep, k, measured ? "page_read" : "page_read_warmup");
                    frame_fields(row, f, 0);
                    row.num("request", request);
                    row.num("page", page);
                    row.num("budget_bytes", cc.budget_bytes);
                    row.num("budget_fraction", a.budget);
                    row.str("cache_state", a.cache_state);
                    row.str("trace", a.trace);
                    row.boolean("one_slot", a.one_slot);
                    cuda::CacheTelemetry t;
                    cuda::CachePage result;
                    row.num("caller_ms", timed([&] { result = engine->read_page(page, &t); }));
                    telemetry(row, t);
                    verify(row, [&] {
                        auto origin = engine->page_origin(page);
                        for (std::size_t i = 0; i < result.mask.size(); ++i) {
                            std::array<std::size_t, 3> q{origin[0] + i % a.page,
                                                         origin[1] + (i / a.page) % a.page,
                                                         origin[2] + i / (a.page * a.page)};
                            bool inside = true;
                            for (unsigned ax = 0; ax < 3; ++ax)
                                inside = inside && q[ax] < g.shape()[ax];
                            if (inside) {
                                auto id = g.id(q);
                                if (result.mask[i] != f.mask[id] || !result.statistics ||
                                    (*result.statistics)[i].total != f.counts[id].total ||
                                    (*result.statistics)[i].high != f.counts[id].high)
                                    throw std::runtime_error("page payload mismatch");
                            } else if (result.mask[i] || result.labels[i] != inactive)
                                throw std::runtime_error("nonempty padding");
                        }
                        Grid local({a.page, a.page, a.page}, {0, 0, 0}, {1, 1, 1});
                        auto expected = rebuild_mask(local, result.mask);
                        for (std::size_t i = 0; i < expected.labels.size(); ++i) {
                            if (expected.labels[i] == inactive) {
                                if (result.labels[i] != inactive)
                                    throw std::runtime_error("page inactive label mismatch");
                            } else {
                                auto q = local.coordinates(expected.labels[i]);
                                for (unsigned ax = 0; ax < 3; ++ax)
                                    q[ax] += origin[ax];
                                if (result.labels[i] != g.id(q))
                                    throw std::runtime_error("page canonical label mismatch");
                            }
                        }
                        if (t.peak_persistent_bytes > cc.budget_bytes)
                            throw std::runtime_error("page budget exceeded");
                    });
                }
            }
        }
        auto row = base(a, g, rep, a.frames, "teardown");
        row.num("teardown_ms", timed([&] { engine.reset(); }));
        row.write();
    }
}
#endif
std::size_t candidates(const Grid &g, const QueryWindow &w) {
    std::size_t n = 1;
    for (unsigned a = 0; a < 3; ++a) {
        std::size_t c = 0;
        for (std::size_t k = 0; k < g.shape()[a]; ++k) {
            std::array<std::size_t, 3> q{};
            q[a] = k;
            auto id = g.id(q);
            c += g.lower(id)[a] < w.upper_m[a] && g.upper(id)[a] > w.lower_m[a];
        }
        n *= c;
    }
    return n;
}
void query_frame(const Options &a, std::size_t frame_index) {
    const auto g = grid(a);
    InputStream w(g, a);
    Frame f;
    auto gen = timed([&] {
        for (std::size_t k = 0; k <= frame_index; ++k) f = w.next();
    });
    Index index;
    auto build = timed([&] { index = rebuild_summaries(g, config(a).roi, f.counts, f.number); });
    std::unique_ptr<PreparedQueryIndex> cpu;
    auto prep = timed([&] { cpu = std::make_unique<PreparedQueryIndex>(g, index); });
    auto sr = base(a, g, 0, frame_index, "preparation");
    sr.str("variant", "cpu-prepared");
    sr.num("preparation_ms", prep);
    sr.num("input_build_ms", build);
    frame_fields(sr, f, gen);
    sr.num("components", index.components.size());
    sr.boolean("valid", true);
    sr.boolean("correct", true);
    sr.write();
#ifdef ROI_BENCH_CUDA
    std::unique_ptr<cuda::GpuQueryIndex> gpu;
    if (a.variant != "cpu") {
        cuda::QueryTelemetry t;
        auto ms = timed([&] { gpu = std::make_unique<cuda::GpuQueryIndex>(g, index, &t); });
        auto row = base(a, g, 0, frame_index, "preparation");
        row.str("variant", "gpu-prepared");
        telemetry(row, t);
        row.num("preparation_ms", ms);
        row.boolean("valid", true);
        row.boolean("correct", true);
        row.write();
    }
#else
    if (a.variant != "cpu")
        throw std::invalid_argument("GPU queries require CUDA build");
#endif
    const auto lo = g.lower(0), hi = g.upper(g.size() - 1);
    // SplitMix64 gives stable seeded interior placements without distribution-library dependencies.
    std::uint64_t state = a.seed;
    auto uniform = [&] {
        state += 0x9e3779b97f4a7c15ULL;
        auto z = state;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return static_cast<double>((z ^ (z >> 31)) >> 11) * 0x1.0p-53;
    };
    for (double volume : {.001, .01, .1, .5, 1.}) {
      for (const std::string position : {"center", "boundary-low", "boundary-high", "interior-0", "interior-1", "outside"}) {
        QueryWindow window{};
        const auto side = std::cbrt(volume);
        for (unsigned k = 0; k < 3; ++k) {
            double offset = .5 * (1 - side);
            if (position == "boundary-low") offset = 0;
            if (position == "boundary-high") offset = 1 - side;
            if (position.find("interior") == 0) offset = uniform() * (1 - side);
            if (position == "outside") offset = 1.125;
            window.lower_m[k] = lo[k] + (hi[k] - lo[k]) * offset;
            window.upper_m[k] = window.lower_m[k] + (hi[k] - lo[k]) * side;
        }
        for (bool components : {false, true}) {
            auto expected = components ? cpu->components_full_scan(window) : cpu->blocks_full_scan(window);
            for (const auto &variant :
                 std::vector<std::string>{"cpu-full", "cpu-subwindow", "cpu-directory", "gpu-full",
                                          "gpu-subwindow", "gpu-directory"}) {
                if ((!components && variant.find("directory") != std::string::npos) ||
                    (a.variant == "cpu" && variant.find("gpu") == 0))
                    continue;
#ifdef ROI_BENCH_CUDA
                cuda::QueryTelemetry latest;
#endif
                auto run = [&](Row &row) {
                    if (variant == "cpu-full")
                        return components ? cpu->components_full_scan(window) : cpu->blocks_full_scan(window);
                    if (variant == "cpu-subwindow")
                        return components ? cpu->components_subwindow(window) : cpu->blocks_subwindow(window);
                    if (variant == "cpu-directory")
                        return cpu->components(window);
#ifdef ROI_BENCH_CUDA
                    auto scan = variant == "gpu-full"        ? cuda::WindowScan::full
                                : variant == "gpu-subwindow" ? cuda::WindowScan::subwindow
                                                             : cuda::WindowScan::directory;
                    (void)row;
                    return gpu->window(window, scan, components, &latest);
#else
                    (void)row;
                    throw std::runtime_error("CUDA disabled");
                    return std::vector<BlockId>{};
#endif
                };
                for (std::size_t rep = 0; rep < a.warmup + a.repeats; ++rep) {
                    auto row = base(a, g, rep < a.warmup ? rep : rep - a.warmup, frame_index,
                                    rep < a.warmup ? "warmup" : "measurement");
                    row.str("variant", variant);
                    row.str("query", components ? "components" : "blocks");
                    row.str("window_id", position);
                    row.num("window_volume_fraction", volume);
                    for (unsigned axis = 0; axis < 3; ++axis) {
                        row.num("window_lower_m_" + std::to_string(axis), window.lower_m[axis]);
                        row.num("window_upper_m_" + std::to_string(axis), window.upper_m[axis]);
                    }
                    row.num("coordinate_candidate_fraction", static_cast<double>(candidates(g, window)) / static_cast<double>(g.size()));
                    row.num("coordinate_candidates", candidates(g, window));
                    if (variant.find("cpu") == 0) {
                        row.num("examined_blocks", variant == "cpu-full" ? g.size() : candidates(g, window));
                        std::size_t hits = 0;
                        if (variant == "cpu-directory")
                            for (const auto &c : index.components) {
                                bool intersects = true;
                                for (unsigned axis = 0; axis < 3; ++axis)
                                    intersects = intersects && c.lower_m[axis] < window.upper_m[axis] &&
                                                 c.upper_m[axis] > window.lower_m[axis];
                                hits += intersects;
                            }
                        row.num("directory_entries",
                                variant == "cpu-directory" ? index.components.size() : 0);
                        row.num("candidate_components", hits);
                    }
                    row.num("occupancy", f.occupancy);
                    row.num("components", index.components.size());
                    row.str(
                        "timing_contract",
                        "prepared repeated query; full topology validation and upload in preparation only");
                    std::vector<BlockId> result;
                    row.num("caller_ms", timed([&] { result = run(row); }));
#ifdef ROI_BENCH_CUDA
                    if (variant.find("gpu") == 0)
                        telemetry(row, latest);
#endif
                    row.num("result_count", result.size());
                    row.num("result_fraction", static_cast<double>(result.size()) / static_cast<double>(components ? std::max<std::size_t>(1, index.components.size()) : g.size()));
                    row.num("cpu_preparation_ms", prep);
                    row.num("queries_per_prepared_index", (components ? 3 : 2) * 30 * (a.repeats + a.warmup));
                    verify(row, [&] {
                        if (result != expected)
                            throw std::runtime_error("exact window result mismatch");
                    });
                }
            }
        }
    }
  }
}
void queries(const Options &a) {
    if (a.repeats < 5) throw std::invalid_argument("spatial queries require at least five repeats");
    if (a.series.empty()) {
        if (a.query_frame_explicit && a.query_frame) throw std::invalid_argument("frame-index requires real series");
        query_frame(a, 0);
    } else {
        const auto n = read_series(a.series).items.size();
        if (a.query_frame_explicit) {
            if (a.query_frame >= n) throw std::out_of_range("frame-index outside evaluation series");
            query_frame(a, a.query_frame);
        } else for (auto k : std::set<std::size_t>{0, n / 2, n - 1}) query_frame(a, k);
    }
}
[[maybe_unused]] void transition_same(const TrackingTransition &x, const TrackingTransition &y) {
    if (x.previous.timestep != y.previous.timestep || x.current.timestep != y.current.timestep ||
        x.previous.snapshot_version != y.previous.snapshot_version ||
        x.current.snapshot_version != y.current.snapshot_version || x.edges.size() != y.edges.size())
        throw std::runtime_error("transition header mismatch");
    for (std::size_t k = 0; k < x.edges.size(); ++k) {
        auto a = x.edges[k];
        auto b = y.edges[k];
        if (a.previous_label != b.previous_label || a.current_label != b.current_label ||
            a.previous_id != b.previous_id || a.current_id != b.current_id ||
            a.shared_blocks != b.shared_blocks || a.flags != b.flags)
            throw std::runtime_error("transition edge mismatch");
    }
    auto events = [](const auto &a, const auto &b) {
        if (a.size() != b.size())
            throw std::runtime_error("event size mismatch");
        for (std::size_t i = 0; i < a.size(); ++i)
            if (a[i].label != b[i].label || a[i].id != b[i].id || a[i].flags != b[i].flags)
                throw std::runtime_error("transition event mismatch");
    };
    events(x.previous_events, y.previous_events);
    events(x.current_events, y.current_events);
}
// Benchmark-local assembly on trusted canonical directory records. The checked
// LineageTracker above remains the independent end-to-end policy oracle.
std::pair<TrackedFrame, TrackingTransition>
assemble_overlap(const TrackedFrame &previous, const Index &current, FrameStamp stamp,
                 const std::map<std::pair<BlockId, BlockId>, std::size_t> &overlap, PersistentId &last) {
    TrackedFrame next{stamp, {}};
    for (const auto &c : current.components)
        next.components.push_back({c.label, 0});
    const auto oldn = previous.components.size(), newn = next.components.size();
    std::map<BlockId, std::size_t> oldslot, newslot;
    for (std::size_t i = 0; i < oldn; ++i)
        oldslot[previous.components[i].label] = i;
    for (std::size_t i = 0; i < newn; ++i)
        newslot[next.components[i].label] = i;
    std::vector<std::size_t> out(oldn), in(newn), sole(newn), parent(oldn + newn);
    for (std::size_t i = 0; i < parent.size(); ++i)
        parent[i] = i;
    auto root = [&](std::size_t i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    };
    for (const auto &entry : overlap) {
        auto x = oldslot.at(entry.first.first), y = newslot.at(entry.first.second);
        ++out[x];
        ++in[y];
        sole[y] = x;
        parent[root(x)] = root(oldn + y);
    }
    std::vector<std::size_t> oldgroup(parent.size()), newgroup(parent.size());
    for (std::size_t i = 0; i < oldn; ++i)
        ++oldgroup[root(i)];
    for (std::size_t i = 0; i < newn; ++i)
        ++newgroup[root(oldn + i)];
    for (std::size_t i = 0; i < newn; ++i) {
        if (in[i] == 1 && out[sole[i]] == 1)
            next.components[i].id = previous.components[sole[i]].id;
        else {
            if (last == UINT64_MAX)
                throw std::overflow_error("tracking ID overflow");
            next.components[i].id = ++last;
        }
    }
    TrackingTransition t{previous.stamp, stamp, {}, {}, {}};
    for (std::size_t i = 0; i < oldn; ++i)
        t.previous_events.push_back({previous.components[i].label, previous.components[i].id,
                                     out[i] ? TrackingEvent::none : TrackingEvent::disappearance});
    for (std::size_t i = 0; i < newn; ++i)
        t.current_events.push_back({next.components[i].label, next.components[i].id,
                                    in[i] ? TrackingEvent::none : TrackingEvent::creation});
    for (const auto &entry : overlap) {
        auto x = oldslot.at(entry.first.first), y = newslot.at(entry.first.second);
        auto flags = TrackingEvent::none;
        if (out[x] == 1 && in[y] == 1)
            flags = flags | TrackingEvent::persistence;
        if (out[x] > 1)
            flags = flags | TrackingEvent::split;
        if (in[y] > 1)
            flags = flags | TrackingEvent::merge;
        if (oldgroup[root(x)] > 1 && newgroup[root(x)] > 1)
            flags = flags | TrackingEvent::many_to_many;
        t.previous_events[x].flags = t.previous_events[x].flags | flags;
        t.current_events[y].flags = t.current_events[y].flags | flags;
        t.edges.push_back({entry.first.first, entry.first.second, previous.components[x].id,
                           next.components[y].id, entry.second, flags});
    }
    return {std::move(next), std::move(t)};
}
void temporal(const Options &a) {
    const auto g = grid(a);
    if (a.warmup) {
        Options warm = a;
        warm.warmup = 0;
        warm.frames = std::min<std::size_t>(3, a.frames);
        warm.repeats = 1;
        warm.experiment += "-warmup";
        temporal(warm);
    }
    for (std::size_t rep = 0; rep < a.repeats; ++rep) {
        InputStream w(g, a);
        std::unique_ptr<LineageTracker> cpu;
        Index previous;
        PersistentId last = 0;
#ifdef ROI_BENCH_CUDA
        std::unique_ptr<cuda::GpuLineageTracker> gpu;
#endif
        for (std::size_t k = 0; k < a.frames; ++k) {
            Frame f;
            auto gen = timed([&] { f = w.next(); });
            Index current;
            auto build = timed([&] { current = rebuild_summaries(g, config(a).roi, f.counts, f.number); });
            auto row = base(a, g, rep, k, "temporal_cpu");
            frame_fields(row, f, gen);
            row.num("input_build_ms", build);
            row.str("variant", "cpu-tracker-checked");
            row.num("components", current.components.size());
            row.str("timing_contract", "checked CPU tracker includes topology validation; isolated overlap "
                                       "probe reported separately, never subtracted");
            TrackingTransition expected;
            double ms = timed([&] {
                if (!k)
                    cpu = std::make_unique<LineageTracker>(g, current, FrameStamp{k, f.number});
                else
                    expected = cpu->advance(g, current, {k, f.number});
            });
            row.num("caller_ms", ms);
            row.boolean("correct", true);
            row.boolean("valid", true);
            row.write();
            if (!k)
                last = static_cast<PersistentId>(current.components.size());
            if (k) { // Fair isolated CPU overlap baseline on already trusted snapshots.
                std::map<std::pair<BlockId, BlockId>, std::size_t> overlap;
                auto orow = base(a, g, rep, k, "temporal_overlap");
                orow.str("variant", "cpu-prepared-overlap");
                orow.str("timing_contract", "trusted canonical arrays; map pair accumulation and host "
                                            "materialization; no topology validation or ID/event assembly");
                orow.num("caller_ms", timed([&] {
                             for (BlockId b = 0; b < g.size(); ++b)
                                 if (previous.labels[b] != inactive && current.labels[b] != inactive)
                                     ++overlap[{previous.labels[b], current.labels[b]}];
                         }));
                orow.num("result_count", overlap.size());
                verify(orow, [&] {
                    if (overlap.size() != expected.edges.size())
                        throw std::runtime_error("CPU overlap edge size mismatch");
                    for (auto &e : expected.edges)
                        if (overlap.at({e.previous_label, e.current_label}) != e.shared_blocks)
                            throw std::runtime_error("CPU overlap count mismatch");
                });
                std::pair<TrackedFrame, TrackingTransition> assembled;
                auto ar = base(a, g, rep, k, "temporal_assembly");
                ar.str("variant", "cpu-prepared-assembly");
                ar.str("timing_contract", "trusted directories and counted overlap pairs; "
                                          "ID/degree/group/edge assembly; validation separate");
                ar.num("caller_ms", timed([&] {
                           assembled =
                               assemble_overlap(cpu->frames()[k - 1], current, {k, f.number}, overlap, last);
                       }));
                ar.num("result_count", assembled.second.edges.size());
                verify(ar, [&] {
                    transition_same(expected, assembled.second);
                    const auto &oracle = cpu->frames()[k].components;
                    if (oracle.size() != assembled.first.components.size())
                        throw std::runtime_error("prepared CPU frame size mismatch");
                    for (std::size_t i = 0; i < oracle.size(); ++i)
                        if (oracle[i].label != assembled.first.components[i].label ||
                            oracle[i].id != assembled.first.components[i].id)
                            throw std::runtime_error("prepared CPU ID mismatch");
                });
            }
#ifdef ROI_BENCH_CUDA
            if (a.variant != "cpu") {
                std::unique_ptr<cuda::GpuQueryIndex> prepared;
                cuda::QueryTelemetry t;
                auto pr = base(a, g, rep, k, "preparation");
                pr.str("variant", "gpu-temporal-prepared");
                pr.num("preparation_ms",
                       timed([&] { prepared = std::make_unique<cuda::GpuQueryIndex>(g, current, &t); }));
                telemetry(pr, t);
                pr.boolean("correct", true);
                pr.boolean("valid", true);
                pr.write();
                auto gr = base(a, g, rep, k, "temporal_gpu");
                gr.str("variant", "gpu-overlap-host-assembly");
                frame_fields(gr, f, 0);
                gr.num("components", current.components.size());
                gr.num("caller_ms", timed([&] {
                           if (!k)
                               gpu = std::make_unique<cuda::GpuLineageTracker>(
                                   *prepared, FrameStamp{k, f.number}, TrackingLimits{}, &t);
                           else
                               gpu->advance(*prepared, {k, f.number}, &t);
                       }));
                telemetry(gr, t);
                verify(gr, [&] {
                    if (k)
                        transition_same(expected, gpu->transitions().back());
                });
                if (k) {
                    for (std::size_t start : std::set<std::size_t>{0, k / 2, k - 1}) {
                        const auto &source = cpu->frames()[start].components;
                        if (source.empty())
                            continue;
                        FrameNode node{start, source.front().label};
                        std::vector<TrackedComponent> answer;
                        auto cr = base(a, g, rep, k, "descendants");
                        cr.str("variant", "cpu-descendants");
                        cr.num("source_frame", start);
                        cr.num("caller_ms", timed([&] { answer = cpu->successors(node, k); }));
                        cr.num("result_count", answer.size());
                        cr.boolean("correct", true);
                        cr.boolean("valid", true);
                        cr.write();
                        std::vector<TrackedComponent> result;
                        auto dr = base(a, g, rep, k, "descendants");
                        dr.str("variant", "gpu-descendants");
                        dr.num("source_frame", start);
                        dr.num("caller_ms", timed([&] { result = gpu->successors(node, k, &t); }));
                        telemetry(dr, t);
                        verify(dr, [&] {
                            if (answer.size() != result.size())
                                throw std::runtime_error("descendant count mismatch");
                            for (std::size_t i = 0; i < answer.size(); ++i)
                                if (answer[i].label != result[i].label || answer[i].id != result[i].id)
                                    throw std::runtime_error("descendant identity mismatch");
                        });
                    }
                }
            }
#else
            if (a.variant != "cpu")
                throw std::invalid_argument("GPU temporal requires CUDA");
#endif
            previous = std::move(current);
        }
    }
}
void particle_run(const Options &a) {
    auto g = grid(a);
    const auto configured_grid = g;
    ParticleSnapshot input;
    double gen = 0;
    std::uint64_t version = 0;
    double input_time = 0;
    RoiConfig cfg{.5 * electron_mass_kg * speed_of_light_m_s * speed_of_light_m_s, .5, 1};
    if (a.energy_explicit || !a.series.empty())
        cfg = config(a).roi;
    else {
        cfg.alpha = a.roi.alpha;
        cfg.minimum_count = a.roi.minimum_count;
    }
    if (a.input.empty())
        gen = timed([&] { input = particles(g, a.particles, a.seed); });
    else {
        gen = timed([&] {
            auto file = read_particle_file(a.input);
            g = Grid(file.shape, file.lower_m, file.upper_m);
            if (!a.series.empty() &&
                (g.shape() != configured_grid.shape() || g.lower(0) != configured_grid.lower(0) ||
                 g.upper(g.size() - 1) != configured_grid.upper(configured_grid.size() - 1)))
                throw std::invalid_argument("particle lattice differs from frozen summary series");
            input = std::move(file.snapshot);
            version = file.iteration;
            input_time = file.time_s;
        });
    }
    for (std::size_t rep = 0; rep < a.warmup + a.repeats; ++rep) {
        auto row =
            base(a, g, rep < a.warmup ? rep : rep - a.warmup, 0, rep < a.warmup ? "warmup" : "measurement");
        if (!a.input.empty()) {
            row.str("particle_input", a.input);
            row.num("iteration", version);
            row.num("time_s", input_time);
            row.fields.erase("summary_sha256");
            row.fields.erase("particle_source_sha256");
            if (!a.series.empty()) {
                const auto spec = read_series(a.series);
                for (std::size_t k = 0; k < spec.items.size(); ++k)
                    if (spec.items[k].iteration == version) {
                        if (spec.items[k].time != input_time) throw std::invalid_argument("particle time differs from summary series");
                        row.num("source_frame_index", k);
                        row.str("summary_sha256", spec.items[k].hash);
                        row.str("particle_source_sha256", spec.items[k].source);
                    }
            }
        }
        row.num("particles", input.particles.size());
        row.num("generation_or_io_ms", gen);
        row.num("E0_J", cfg.energy_threshold_J);
        row.num("alpha", cfg.alpha);
        row.num("Nmin", cfg.minimum_count);
        auto summary = row;
        summary.str("kind", rep < a.warmup ? "particle_summary_warmup" : "particle_summary");
        summary.str("output_contract", "dense host Counts total/high for every grid block; no index construction");
        summary.str("timing_contract", "independently timed public summarize API; GPU includes host validation/packing, allocation, H2D, kernel, D2H, cleanup; no reconstruction");
        std::vector<Counts> counts;
        if (a.variant == "cpu")
            summary.num("caller_ms", timed([&] { counts = summarize(g, cfg, input); }));
#ifdef ROI_BENCH_CUDA
        else if (a.variant == "b2") {
            cuda::ParticleTelemetry t;
            summary.num("caller_ms", timed([&] { counts = cuda::summarize_particles(g, cfg, input, &t); }));
            summary.num("particle_host_pack_ms", t.host_validation_pack_ms);
            summary.num("particle_pipeline_ms", t.particle_pipeline_ms);
            summary.num("particle_h2d_bytes", t.particle_h2d_bytes);
            summary.num("counts_d2h_bytes", t.counts_d2h_bytes);
            summary.num("api_ms", t.end_to_end_ms);
            particle_extended(summary, t);
        }
#endif
        else throw std::invalid_argument("particles variant cpu or b2 required");
        summary.num("summary_blocks", counts.size());
        summary.str("summary_validation", "exact total/high counts for every grid block against CPU summarize outside timing");
        verify(summary, [&] { counts_same(summarize(g, cfg, input), counts); });
        row.str("timing_contract", "whole particle reconstruction API including summary and index construction; independent of summary-only sample");
        Index actual;
        if (a.variant == "cpu")
            row.num("caller_ms", timed([&] { actual = rebuild_particles(g, cfg, input, version); }));
#ifdef ROI_BENCH_CUDA
        else if (a.variant == "b2") {
            cuda::ParticleTelemetry t;
            row.num("caller_ms",
                    timed([&] { actual = cuda::rebuild_particles(g, cfg, input, version, &t); }));
            row.num("particle_host_pack_ms", t.host_validation_pack_ms);
            row.num("particle_pipeline_ms", t.particle_pipeline_ms);
            row.num("particle_h2d_bytes", t.particle_h2d_bytes);
            row.num("counts_d2h_bytes", t.counts_d2h_bytes);
            row.num("reconstruction_counts_h2d_bytes", t.reconstruction_counts_h2d_bytes);
            Row reconstruction;
            telemetry(reconstruction, t.reconstruction);
            for (const auto &field : reconstruction.fields)
                row.fields["reconstruction_" + field.first] = field.second;
            telemetry(row, t.reconstruction);
            particle_extended(row, t);
            row.num("api_ms", t.end_to_end_ms);
        }
#endif
        else
            throw std::invalid_argument("particles variant cpu or b2 required");
        row.num("components", actual.components.size());
        row.num("host_output_capacity_bytes", actual.mask.capacity() * sizeof(std::uint8_t) +
                                                  actual.labels.capacity() * sizeof(BlockId) +
                                                  actual.components.capacity() * sizeof(Component));
        row.num("active_blocks", std::count(actual.mask.begin(), actual.mask.end(), std::uint8_t{1}));
        row.num("occupancy",
                static_cast<double>(std::count(actual.mask.begin(), actual.mask.end(), std::uint8_t{1})) /
                    static_cast<double>(g.size()));
        row.num("delta", 0);
        verify(row, [&] {
            auto host = summarize(g, cfg, input);
#ifdef ROI_BENCH_CUDA
            if (a.variant == "b2") {
                auto device = cuda::summarize_particles(g, cfg, input);
                counts_same(host, device);
            }
#endif
            require_same(g, rebuild_summaries(g, cfg, host, version), actual);
        });
    }
}
void real(Options a) {
    if (a.series.empty())
        throw std::invalid_argument("real needs --series verified portable contract");
    auto spec = read_series(a.series);
    a.frames = spec.items.size();
    a.geometry = "real";
    sequences(a);
}
} // namespace
int main(int argc, char **argv) {
    try {
        auto a = parse(argc, argv);
        if (!a.series.empty() && !a.frames_explicit)
            a.frames = read_series(a.series).items.size();
        if (a.command == "sequence")
            sequences(a);
        else if (a.command == "construction")
            construction(a);
        else if (a.command == "queries")
            queries(a);
        else if (a.command == "temporal")
            temporal(a);
        else if (a.command == "particles")
            particle_run(a);
        else if (a.command == "real")
            real(a);
#ifdef ROI_BENCH_CUDA
        else if (a.command == "calibrate")
            calibrate(a);
        else if (a.command == "cache")
            cache(a);
#endif
        else
            throw std::invalid_argument("unknown or CUDA-only subcommand");
        Row complete;
        complete.str("kind", "completion");
        complete.str("experiment_id", a.experiment);
        complete.num("emitted_rows", Row::emitted);
        complete.write();
        return 0;
    } catch (const std::exception &e) {
        Row r;
        r.str("schema", "roi-benchmark-v1");
        r.str("kind", "fatal");
        r.boolean("correct", false);
        r.boolean("valid", false);
        r.str("failure", e.what());
        r.write();
        std::cerr << e.what() << '\n';
        return 1;
    }
}
