#include "common.hpp"
#include <fftw3.h>
#include <memory>
using namespace app;
namespace {
struct FFTW {
    Index n;
    using Buffer = std::unique_ptr<fftw_complex, decltype(&fftw_free)>;
    Buffer in, out;
    fftw_plan plan{};
    double setup;
    FFTW(const Vec& x, unsigned flags, Index side)
        : n(x.size()), in(fftw_alloc_complex(n), fftw_free), out(fftw_alloc_complex(n), fftw_free) {
        if (!in || !out)
            throw std::bad_alloc();
        auto t = Clock::now();
        plan =
            side ? fftw_plan_dft_2d(int(side), int(side), in.get(), out.get(), FFTW_FORWARD, flags)
                 : fftw_plan_dft_1d(int(n), in.get(), out.get(), FFTW_FORWARD, flags);
        setup = ns(t);
        need(plan, "FFTW plan failed");
        for (Index j = 0; j < n; j++) {
            in.get()[j][0] = x[j].real();
            in.get()[j][1] = x[j].imag();
        }
    }
    FFTW(const FFTW&) = delete;
    ~FFTW() {
        if (plan)
            fftw_destroy_plan(plan);
    }
    void execute() const {
        fftw_execute(plan);
    }
    Vec result() const {
        Vec y(n);
        for (Index i = 0; i < n; i++)
            y[i] = C(out.get()[i][0], out.get()[i][1]);
        return y;
    }
};
struct Times {
    double median, minimum;
    Index batch;
};
template <class F> double sample(Index batch, const F& fn) {
    auto t = Clock::now();
    for (Index j = 0; j < batch; j++)
        fn();
    return ns(t) / double(batch);
}
template <class F> Index calibrate(Index ms, const F& fn) {
    fn();
    Index batch = 1;
    for (;;) {
        double elapsed = sample(batch, fn) * batch;
        if (elapsed >= ms * 1.e6 || batch >= (Index(1) << 22))
            return batch;
        batch *= std::clamp(Index((ms * 1.e6) / std::max(1., elapsed)), Index(2), Index(16));
    }
}
template <class A, class B>
std::pair<Times, Times> compare(Index samples, Index ms, const A& a, const B& b) {
    Index na = calibrate(ms, a), nb = calibrate(ms, b);
    std::vector<double> ta(samples), tb(samples);
    // Alternate order to distribute warm-up and drift across both plans.
    for (Index i = 0; i < samples; i++) {
        if (i % 2) {
            tb[i] = sample(nb, b);
            ta[i] = sample(na, a);
        } else {
            ta[i] = sample(na, a);
            tb[i] = sample(nb, b);
        }
    }
    auto times = [](auto& t, Index n) {
        std::sort(t.begin(), t.end());
        return Times{t[t.size() / 2], t.front(), n};
    };
    return {times(ta, na), times(tb, nb)};
}
struct Options {
    Index samples = 5, ms = 10, seed = 17;
    unsigned flags = FFTW_ESTIMATE;
    const char* planner() const {
        return flags == FFTW_PATIENT ? "patient" : flags == FFTW_MEASURE ? "measure" : "estimate";
    }
};
struct Run {
    Index n, levels;
    bool good;
    std::vector<Mode> modes;
    Index side = 0;
};
void bench(const Run& r, const Options& cfg) {
    need(r.n > 0 && r.n <= (Index(1) << 22), "unsupported benchmark length");
    auto x = input(r.n, cfg.seed);
    FFTW ref(x, cfg.flags, r.side);
    ref.execute();
    Vec target = ref.result();
    for (Mode mode : r.modes) {
        cyclic::Stats st;
        cyclic::Config c;
        c.central_levels = r.levels;
        c.good_first = r.good;
        c.dyadic.mode = mode;
        c.dyadic.explicit_leaf = mode == Mode::Cells;
        auto start = Clock::now();
        std::function<void(Vec&)> p;
        if (r.side) {
            dyadic::Pairs plan({r.side}, c.dyadic, st.dyadic);
            p = [plan = std::move(plan), &x](Vec& out) { plan.apply_into(x, out); };
        } else
            p = [plan = cyclic::Plan(r.n, c, st), &x](Vec& out) { out = plan(x); };
        auto setup = ns(start);
        auto constants = st.constants;
        st = {};
        Vec y(r.n);
        p(y);
        auto once = st;
        auto e = relative_error(y, target);
        need(e < 1.e-8, "transform failed FFTW comparison");
        auto [t, f] = compare(cfg.samples, cfg.ms, [&] { p(y); }, [&] { ref.execute(); });
        need(relative_error(y, target) < 1.e-8, "repeated transform failed FFTW comparison");
        auto& d = once.dyadic;
        std::cout << r.side << ',' << r.n << ',' << r.levels << ',' << r.good << ',' << name(mode)
                  << ',' << cfg.seed << ',' << cfg.samples << ',' << t.batch << ',' << f.batch
                  << ',' << cfg.planner() << ',' << setup << ',' << t.median << ',' << t.minimum
                  << ',' << ref.setup << ',' << f.median << ',' << f.minimum << ','
                  << t.median / f.median << ',' << e << ',' << constants << ','
                  << once.max_spectral_words << ',' << d.pairs << ',' << d.g.max_depth << ','
                  << d.g.cell.max_cell_words << ',' << d.max_control_words << ',' << d.delta_calls
                  << '\n'
                  << std::flush;
    }
}
}

int main(int argc, char** argv) {
    try {
        Options c;
        std::vector<Mode> all{Mode::Cells, Mode::Folded, Mode::Shared, Mode::Stream};
        Run custom{72, 0, true, all};
        bool suite = false;
        for (int i = 1; i < argc; i++) {
            std::string arg = argv[i];
            auto next = [&]() {
                need(i + 1 < argc, "missing argument");
                return std::string(argv[++i]);
            };
            if (arg == "--suite")
                suite = true;
            else if (arg == "--n") {
                custom.n = number(next());
                custom.side = 0;
            } else if (arg == "--pair") {
                custom.side = number(next());
                need(custom.side >= 2 && std::has_single_bit(custom.side),
                     "dyadic pair order required");
                custom.n = checked_mul(custom.side, custom.side, Index(1) << 22);
                custom.good = false;
                custom.levels = 0;
                if (custom.side > 8 && custom.modes == all)
                    custom.modes = {Mode::Folded, Mode::Stream};
            } else if (arg == "--levels")
                custom.levels = number(next());
            else if (arg == "--cyclic")
                custom.good = false;
            else if (arg == "--mode")
                custom.modes = {mode(next())};
            else if (arg == "--samples")
                c.samples = number(next());
            else if (arg == "--ms")
                c.ms = number(next());
            else if (arg == "--seed")
                c.seed = number(next());
            else if (arg == "--measure" || arg == "--patient") {
                need(c.flags == FFTW_ESTIMATE, "choose one FFTW planner");
                c.flags = arg == "--measure" ? FFTW_MEASURE : FFTW_PATIENT;
            } else if (arg == "--help") {
                std::cout
                    << "alman_bench [--suite] [--pair M] [--n N --cyclic --levels 1 --mode stream] "
                    << "[--samples 5] [--ms 10] [--measure|--patient] [--seed 17]\n"
                    << "Default: all four modes, N=72, direct CRT, zero central levels.\n";
                return 0;
            } else
                throw std::invalid_argument("unknown option " + arg);
        }
        need(c.samples > 0 && c.samples % 2 && c.samples <= 101 && c.ms <= 1000,
             "odd 1..101 samples, 0..1000 ms");
        std::cerr << fftw_version << " | " << c.planner() << " | single thread | seed " << c.seed
                  << '\n';
        std::cout
            << std::setprecision(12)
            << "side,n,levels,good_first,mode,seed,samples,batch,fftw_batch,fftw_plan,setup_ns,median_ns,min_ns,"
            << "fftw_setup_ns,fftw_median_ns,fftw_min_ns,ratio,relative_l2,coefficient_words,max_spectral_words,"
            << "paired_calls,g_depth,cell_state_words,control_state_words,delta_calls\n";
        if (!suite)
            bench(custom, c);
        else {
            for (auto& r :
                 std::vector<Run>{{41, 1, false, all},
                                  {72, 0, true, all},
                                  {143, 0, true, all},
                                  {323, 0, true, {Mode::Folded, Mode::Shared, Mode::Stream}}})
                bench(r, c);
            for (Index m : {2, 4, 8, 16, 32, 64, 128, 256, 512, 1024}) {
                std::vector<Mode> modes =
                    m <= 8 ? all : std::vector<Mode>{Mode::Folded, Mode::Stream};
                bench({m * m, 0, false, modes, m}, c);
            }
            for (Index n : {256, 1024, 4096, 6864, 16384, 65536, 262144, 1048576})
                bench({n, 1, false, {Mode::Stream}}, c);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "alman_bench: " << e.what() << "\n";
        return 2;
    }
}
