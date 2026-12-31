#include "benchmark.hpp"
#include "square_ops.hpp"
#include <array>
#include <cstdlib>
#include <numeric>
#include <string>
using namespace app;
namespace {
using namespace alman::dyadic::square_ops;
struct Options {
    Index side = 256, samples = 11, ms = 40, seed = 17;
    bool no_simd = false, print_plan = false, short_list = false, raw = false, verify = false;
    std::string plan = "patient";
    unsigned flags = FFTW_PATIENT;
};

template <Index M> struct Controls {
    static constexpr Index N = M * M;
    const Vec& input;
    Vec& out;
    Vec roots, diag, scratch;
    Shape reverse, negative;
    dyadic::Stats stats;
    dyadic::Pairs release;
    explicit Controls(const Vec& x, Vec& y)
        : input(x), out(y), roots(M), diag(N), scratch(N), reverse(M), negative(M),
          release({M}, {}, stats) {
        for (Index j = 0; j < M; ++j) {
            roots[j] = root(j, M);
            reverse[j] = reversed(j, M);
            negative[j] = reversed((-j) & (M - 1), M);
        }
        for (Index j = 0; j < N; ++j)
            diag[j] = roots[((j / M) * (j % M)) % M];
    }
    void reorder(C* x) const {
        for (Index j = 0; j < M; ++j)
            if (reverse[j] > j)
                std::swap_ranges(x + j * M, x + (j + 1) * M, x + reverse[j] * M);
    }
    // The unoptimized version writes natural frequencies before the shift,
    // then restores bit-reversed order for the inverse transform.
    template <bool natural, bool fused_center, bool fused_end> void shift() {
        static_assert(!natural || !fused_center);
        C* x = out.data();
        C* first = fused_center ? x : scratch.data();
        for (Index i = 0; i < N; i++)
            first[i] = multiply(input[i], diag[i]);
        sweep<false, M, fused_center>(first, M, roots);
        if constexpr (fused_center) {
            center<M>(x, scratch.data(), reverse);
        } else {
            if constexpr (natural)
                reorder(first);
            for (Index j = 0; j < M; j++) {
                Index k = natural ? j : reverse[j];
                const C* row = first + j * M;
                std::copy_n(row + M - k, k, x + j * M);
                std::copy_n(row, M - k, x + j * M + k);
            }
            if constexpr (natural)
                reorder(x);
        }
        sweep<true, M, fused_center>(x, M, roots);
        if constexpr (fused_end)
            finish<M>(x, diag);
        else {
            for (Index i = 0; i < N; ++i)
                x[i] = multiply(x[i], diag[i]);
            constexpr Index T = 8;
            for (Index a = 0; a < M; a += T)
                for (Index b = 0; b <= a; b += T)
                    for (Index j = a; j < a + T; ++j)
                        for (Index k = b; k < b + T && k < j; ++k)
                            std::swap(x[j * M + k], x[k * M + j]);
        }
    }

    // Ordinary, separable 2D DFT. Pack eight rows at a time. The unscaled
    // inverse DIT sweep computes a forward transform on a time-reversed
    // input, so read row -bit_reverse(j) and store column u at
    // bit_reverse(-u). Fold both permutations into the tile loads.
    // Each vertical butterfly acts on different rows at the same column
    // and commutes with the horizontal transform applied to every row.
    template <bool fused> void rowcol() {
        constexpr Index W = 8;
        constexpr Index R = ((std::bit_width(M) - 1) & 1) ? 2 : 4;
        C* x = out.data();
        C* tile = scratch.data();
        for (Index base = 0; base < M; base += W) {
            std::array<const C*, W> src;
            for (Index r = 0; r < W; r++)
                src[r] = input.data() + ((-reverse[base + r]) & (M - 1)) * M;
            for (Index u = 0; u < M; u++) {
                auto q = tile + negative[u] * W;
                if constexpr (!fused) {
                    for (Index r = 0; r < W; r++)
                        q[r] = src[r][u];
                } else {
                    // Start the column FFT while loading the row FFTs.
                    for (Index j = 0; j < W; j += R) {
                        auto a = src[j][u], b = src[j + 1][u];
                        if constexpr (R == 2) {
                            q[j] = a + b;
                            q[j + 1] = a - b;
                        } else {
                            auto c = src[j + 2][u], d = src[j + 3][u];
                            auto t = a + b, p = a - b, e = c + d, f = rot(c - d);
                            q[j] = t + e;
                            q[j + 1] = p + f;
                            q[j + 2] = t - e;
                            q[j + 3] = p - f;
                        }
                    }
                }
            }
            sweep<true, M, false, W>(tile, M, roots);
            for (Index k = 0; k < M; k++)
                for (Index r = 0; r < W; r++)
                    x[(base + r) * M + k] = tile[k * W + r];
        }
        sweep<true, M, fused>(x, M, roots);
    }
    // Shift directly in the output using at most half a row of scratch.
    void inplace() {
        C* x = out.data();
        C* tmp = scratch.data();
        for (Index i = 0; i < N; ++i)
            x[i] = multiply(input[i], diag[i]);
        sweep<false, M>(x, M, roots);
        for (Index j = 1; j < M; j++) {
            Index k = reverse[j];
            C* row = x + j * M;
            if (k <= M / 2) {
                std::copy_n(row + M - k, k, tmp);
                std::copy_backward(row, row + M - k, row + M);
                std::copy_n(tmp, k, row);
            } else {
                std::copy_n(row, M - k, tmp);
                std::copy(row + M - k, row + M, row);
                std::copy_n(tmp, M - k, row + k);
            }
        }
        sweep<true, M>(x, M, roots);
        finish<M>(x, diag);
    }
};

struct Candidate {
    std::string name;
    std::function<void()> run;
    Index batch = 0;
    double error = 0;
    std::vector<double> times;
    double median() const {
        auto sorted = times;
        std::sort(sorted.begin(), sorted.end());
        return sorted[sorted.size() / 2];
    }
};
template <Index M> void compare_controls(const Options& cfg, const Vec& x) {
    Vec y(M * M);
    FFTW ref(x, cfg.flags | (cfg.no_simd ? FFTW_NO_SIMD : 0), M);
    std::string planner = cfg.plan + (cfg.no_simd ? "-no-simd" : "");
    if (!cfg.verify) {
#if defined(ALMAN_NEON)
        std::cerr << "C++ radix-4 butterflies: explicit complex NEON\n";
#else
        std::cerr << "C++ radix-4 butterflies: portable (compiler vectorization allowed)\n";
#endif
        std::cerr << fftw_version << " | " << planner << " | M=" << M << " | seed=" << cfg.seed
                  << " | setup_ms=" << ref.setup / 1e6 << "\n";
    }
    if (cfg.print_plan) {
        char* description = fftw_sprint_plan(ref.plan);
        if (description) {
            std::cerr << description << '\n';
            std::free(description);
        }
    }
    ref.execute();
    Vec expected = (cfg.verify && M <= 32) ? direct_pair(x, M) : ref.result();
    Controls<M> c(x, y);
    std::vector<Candidate> methods;
    auto add = [&](const char* name, auto fn) { methods.push_back({name, fn, 0, 0, {}}); };
    add("fftw", [&] { ref.execute(); });
    add("stream", [&] { c.release.apply_into(x, y); });
    add("rowcol", [&] { c.template rowcol<true>(); });
    if (!cfg.short_list) {
        add("rowcol_split", [&] { c.template rowcol<false>(); });
        add("literal", [&] { c.template shift<true, false, false>(); });
        add("ordered", [&] { c.template shift<false, false, false>(); });
        add("split", [&] { c.template shift<false, false, true>(); });
        add("inplace", [&] { c.inplace(); });
        add("center", [&] { c.template shift<false, true, false>(); });
        add("combined", [&] { c.template shift<false, true, true>(); });
    }

    auto check = [&](Candidate& v) {
        std::fill(y.begin(), y.end(), C{std::numeric_limits<double>::quiet_NaN(), 0});
        v.run();
        double e =
            v.name == "fftw" ? relative_error(ref.result(), expected) : relative_error(y, expected);
        if (!(e < 1.e-11))
            throw std::runtime_error(v.name + " failed the DFT comparison");
        v.error = std::max(v.error, e);
    };
    auto check_input = [&] {
        for (Index j = 0; j < x.size(); ++j)
            need(x[j] == C(ref.in.get()[j][0], ref.in.get()[j][1]), "benchmark changed the input");
    };
    for (auto& v : methods) {
        check(v);
        if (!cfg.verify)
            v.batch = calibrate(cfg.ms, v.run);
    }
    check_input();
    if (cfg.verify)
        return;

    // Each block times every candidate once. Shuffle within blocks so
    // each candidate samples the same warm-up and frequency drift.
    std::vector<Index> order(methods.size());
    std::iota(order.begin(), order.end(), 0);
    std::mt19937_64 rng(cfg.seed + M * 391);
    std::cout << std::setprecision(13);
    if (cfg.raw)
        std::cout << "side,seed,planner,mode,round,position,batch,ns,relative_l2\n";
    for (Index i = 0; i < cfg.samples; ++i) {
        std::shuffle(order.begin(), order.end(), rng);
        for (Index pos = 0; pos < order.size(); ++pos) {
            auto& v = methods[order[pos]];
            double t = sample(v.batch, v.run);
            v.times.push_back(t);
            if (cfg.raw)
                std::cout << M << ',' << cfg.seed << ',' << planner << ',' << v.name << ',' << i
                          << ',' << pos << ',' << v.batch << ',' << t << ',' << v.error << '\n';
        }
    }
    for (auto& v : methods)
        check(v);
    check_input();
    if (cfg.raw)
        return;
    std::cout << "side,seed,planner,mode,samples,batch,median_us,ratio_to_fftw,relative_l2\n";
    const double fftw = methods.front().median();
    for (auto& v : methods)
        std::cout << M << ',' << cfg.seed << ',' << planner << ',' << v.name << ',' << cfg.samples
                  << ',' << v.batch << ',' << v.median() / 1.e3 << ',' << v.median() / fftw << ','
                  << v.error << '\n';
}
template <Index M> void experiment(const Options& cfg) {
    compare_controls<M>(cfg, input(M * M, cfg.seed));
    if (!cfg.verify)
        return;
    compare_controls<M>(cfg, input(M * M, cfg.seed + 1));
    Vec impulse(M * M);
    impulse[M * (M - 3) + M / 2 + 1] = C{.5, -1};
    compare_controls<M>(cfg, impulse);
    compare_controls<M>(cfg, Vec(M * M, C{1, -.25}));
    Vec tone(M * M);
    for (Index a = 0; a < M; a++)
        for (Index b = 0; b < M; b++)
            tone[a * M + b] = root(3 * a + 5 * b, M);
    compare_controls<M>(cfg, tone);
    compare_controls<M>(cfg, Vec(M * M));
    std::cout << "Verified all controls at " << M << " x " << M << " against "
              << (M <= 32 ? "direct DFT" : "FFTW") << "\n";
}

int main_controls(int argc, char** argv) {
    Options cfg;
    bool planner_seen = false;
    for (int i = 1; i < argc; ++i) {
        std::string_view option = argv[i];
        auto next = [&]() {
            need(i + 1 < argc, "missing argument");
            return std::string_view(argv[++i]);
        };
        if (option == "--pair")
            cfg.side = number(next());
        else if (option == "--samples")
            cfg.samples = number(next());
        else if (option == "--ms")
            cfg.ms = number(next());
        else if (option == "--seed")
            cfg.seed = number(next());
        else if (option == "--quick")
            cfg.short_list = true;
        else if (option == "--raw")
            cfg.raw = true;
        else if (option == "--verify")
            cfg.verify = true;
        else if (option == "--fftw-no-simd")
            cfg.no_simd = true;
        else if (option == "--plan")
            cfg.print_plan = true;
        else if (option == "--estimate" || option == "--measure" || option == "--patient" ||
                 option == "--exhaustive") {
            need(!planner_seen, "choose one FFTW planner");
            planner_seen = true;
            cfg.plan = option.substr(2);
            cfg.flags = option == "--estimate"  ? FFTW_ESTIMATE
                        : option == "--measure" ? FFTW_MEASURE
                        : option == "--patient" ? FFTW_PATIENT
                                                : FFTW_EXHAUSTIVE;
        } else if (option == "--help") {
            std::cout << R"(alman_controls [--pair 256] [--seed 17] [--samples 11] [--ms 40]
               [--estimate|--measure|--patient|--exhaustive] [--fftw-no-simd]
               [--plan] [--quick] [--raw] [--verify]
Default planner is PATIENT. --plan prints the FFTW execution plan.
--quick   Compare FFTW, the public row shift and a conventional row-column FFT.
--raw     Write one CSV record per timed batch instead of the medians.
--verify  Check six inputs for every implementation without timing.
)";
            return 0;
        } else
            throw std::invalid_argument("unknown option " + std::string(option));
    }
    need(cfg.samples > 0 && cfg.samples <= 101 && (cfg.samples % 2) && cfg.ms <= 1000,
         "odd samples 1..101, ms 0..1000");
    need(!(cfg.verify && (cfg.raw || cfg.short_list)),
         "--verify requires all methods and no --raw");
    switch (cfg.side) {
    case 16:
        experiment<16>(cfg);
        break;
    case 32:
        experiment<32>(cfg);
        break;
    case 64:
        experiment<64>(cfg);
        break;
    case 128:
        experiment<128>(cfg);
        break;
    case 256:
        experiment<256>(cfg);
        break;
    case 512:
        experiment<512>(cfg);
        break;
    case 1024:
        experiment<1024>(cfg);
        break;
    default:
        throw std::invalid_argument("expected a power of two from 16 to 1024");
    }
    return 0;
}
}
int main(int argc, char** argv) {
    try {
        return main_controls(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "alman_controls: " << e.what() << '\n';
        return 2;
    }
}
