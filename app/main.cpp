#include "common.hpp"
#include <fstream>
using namespace app;
static void help() {
    std::cout << R"(alman run N    [options]    unnormalized forward DFT
alman pair M   [options]    unnormalized M by M DFT
alman phase M  [options]    compare explicit and reduced phase operations
alman ablate M [options]    disable and enable the triangular correction

  --mode cells|folded|shared|stream      default stream, ablate uses folded
  --levels K       central binomial reductions before the dyadic lift (default 1)
  --good-first     start with the maximal prime powers of N
  --joint K        jointly lift up to K equal-size terminal orders (default 2)
  --reversible     evaluate all outer signs and both independent input copies
  --gamma          expand the Appendix G signed flips
  --seed N         reproducible input (default 17)
  --input FILE     one real/imaginary pair per sample, or - for stdin
  --dump           write all output bins to stdout and diagnostics to stderr
)";
}
static Vec read(const std::string& path, Index n, Index seed) {
    if (path.empty())
        return input(n, seed);
    std::ifstream stream;
    if (path != "-") {
        stream.open(path);
        need(bool(stream), "cannot open input file");
    }
    auto& in = path == "-" ? std::cin : stream;
    Vec v(n);
    double a, b;
    for (auto& z : v) {
        need(bool(in >> a >> b) && std::isfinite(a) && std::isfinite(b),
             "expected finite pairs of real numbers");
        z = {a, b};
    }
    std::string extra;
    need(!(in >> extra), "extra input after last complex sample");
    return v;
}
static int run(int argc, char** argv) {
    if (argc == 1 || std::string_view(argv[1]) == "--help") {
        help();
        return 0;
    }
    need(argc >= 3, "usage: alman run N [options]");
    std::string action = argv[1];
    bool single = action == "run", phase = action == "phase", ablate = action == "ablate";
    need(single || phase || ablate || action == "pair", "expected run, pair, phase or ablate");
    Index m = number(argv[2]);
    need(m > 0 && m <= (Index(1) << 22), "order must be in 1..4194304");
    if (!single)
        need(m >= 2 && std::has_single_bit(m), "pair order must be a power of two >=2");
    Index n = single ? m : checked_mul(m, m, Index(1) << 22);
    cyclic::Config c;
    std::string path;
    bool dump = false, reversible = false, explicit_mode = false;
    Index seed = 17;
    for (int i = 3; i < argc; i++) {
        std::string arg = argv[i];
        auto next = [&]() {
            need(i + 1 < argc, "missing argument");
            return std::string(argv[++i]);
        };
        if (arg == "--mode") {
            c.dyadic.mode = mode(next());
            explicit_mode = true;
        } else if (arg == "--seed")
            seed = number(next());
        else if (arg == "--input")
            path = next();
        else if (arg == "--joint")
            c.joint_axes = number(next());
        else if (arg == "--levels")
            c.central_levels = number(next());
        else if (arg == "--good-first")
            c.good_first = true;
        else if (arg == "--reversible")
            reversible = true;
        else if (arg == "--gamma")
            c.dyadic.expand_gamma = true;
        else if (arg == "--dump")
            dump = true;
        else
            throw std::invalid_argument("unknown option " + arg);
    }
    need(!reversible || single, "reversible requires run");
    if (ablate) {
        if (!explicit_mode)
            c.dyadic.mode = Mode::Folded;
        need(c.dyadic.mode == Mode::Cells || c.dyadic.mode == Mode::Folded,
             "ablate supports cells or folded");
        need(m <= 512, "ablation supports orders up to 512");
    }
    c.dyadic.explicit_leaf = c.dyadic.mode == Mode::Cells;
    if (c.dyadic.expand_gamma)
        need(c.dyadic.mode == Mode::Cells || c.dyadic.mode == Mode::Folded,
             "--gamma requires cells or folded");
    if (phase) {
        need(m <= 16, "phase comparison supports orders up to 16");
        need(!dump && !explicit_mode && !c.dyadic.expand_gamma,
             "phase supports --seed and --input");
    }
    if (!single)
        need(!c.good_first && c.central_levels == 1 && c.joint_axes == 2,
             "reduction options require run");
    auto x = read(path, n, seed);
    Vec y, expected;
    cyclic::Stats st;
    std::ostream& log = dump ? std::cerr : std::cout;
    log << std::setprecision(10);
    if (phase) {
        auto& s = st.dyadic;
        cell::Pair k(
            m, [&](const Vec& v) { return walsh::synchronized(v, {m}, s.base); }, s.g.cell);
        auto t = Clock::now();
        auto a = k.physical(x);
        auto dt = ns(t);
        t = Clock::now();
        auto b = k.folded(x);
        auto ft = ns(t);
        double err = relative_error(a, b);
        log << "order=" << m << " physical_state_words=" << k.physical_size()
            << " data_plane_words=" << n << " physical_ns=" << dt << " folded_ns=" << ft
            << " relative_l2=" << err << "\n";
        return err < 1e-9 ? 0 : 1;
    }

    log << "mode=" << name(c.dyadic.mode) << " entries=" << n;
    if (path.empty())
        log << " seed=" << seed;
    else
        log << " input=provided";
    log << "\n";
    double setup = 0, elapsed = 0, aux = 0;
    if (single) {
        auto t = Clock::now();
        cyclic::Plan plan(m, c, st);
        setup = ns(t);
        log << plan.describe() << "\n";
        Vec z;
        if (reversible)
            z = input(m, seed + 1);
        st = {};
        t = Clock::now();
        if (reversible) {
            auto both = plan.reversible(x, z);
            elapsed = ns(t);
            y = std::move(both.first);
            auto saved = st;
            aux = relative_error(both.second, m <= 4096 ? direct(z) : plan(z));
            st = saved;
            log << "second_relative_l2=" << aux
                << " second_reference=" << (m <= 4096 ? "direct" : "projected") << "\n";
        } else {
            y = plan(x);
            elapsed = ns(t);
        }
        if (m <= 4096)
            expected = direct(x);
    } else {
        if (m <= 128 || ablate)
            expected = direct_pair(x, m);
        if (ablate) {
            c.dyadic.correct = false;
            dyadic::Pairs raw({m}, c.dyadic, st.dyadic);
            auto z = raw.apply(x);
            log << "uncorrected_relative_l2=" << relative_error(z, expected) << "\n";
            c.dyadic.correct = true;
            st = {};
        }
        auto t = Clock::now();
        dyadic::Pairs plan({m}, c.dyadic, st.dyadic);
        setup = ns(t);
        t = Clock::now();
        y = plan.apply(x);
        elapsed = ns(t);
    }
    describe(log, st);
    log << "setup_ns=" << setup << " execute_ns=" << elapsed;
    double err = 0;
    if (!expected.empty()) {
        err = relative_error(y, expected);
        log << " direct_relative_l2=" << err;
    } else
        log << " direct_reference=skipped";
    log << "\n";
    for (auto v : y)
        need(std::isfinite(v.real()) && std::isfinite(v.imag()), "nonfinite output");
    if (dump) {
        std::cout << std::setprecision(17);
        for (auto z : y)
            std::cout << z.real() << ' ' << z.imag() << '\n';
    }
    return err < 1e-8 && aux < 1e-8 ? 0 : 1;
}
int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "alman: " << e.what() << "\n";
        return 2;
    }
}
