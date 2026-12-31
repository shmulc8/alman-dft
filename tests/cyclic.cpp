#include "alman/cyclic.hpp"
#include "reference.hpp"
using namespace alman;
using namespace alman::cyclic;
int main() {
    for (Index j = 2; j <= 200000; j++) {
        auto m = length(j, true);
        need(j < 8 * m && m <= j / 2, "central binomial length");
        auto f = prime_powers(m);
        need(volume(f) == m, "prime powers");
        for (auto q : f)
            need(q <= 2 * std::log2(j), "prime power bound");
    }
    Stats s;
    double worst = 0;
    for (Index n = 1; n <= 150; n++) {
        auto x = ref::random(n, n * 67);
        auto target = ref::dft(x);
        for (Index level = 0; level <= 2; level++)
            for (bool good : {false, true}) {
                Config c;
                c.central_levels = level;
                c.good_first = good;
                Plan p(n, c, s);
                worst = std::max(worst, ref::check(p(x), target, 1.e-10));
            }
    }
    std::cout << "cyclic sizes 1..150, 6 configurations, max error=" << worst << std::endl;
    worst = 0;
    for (Index n : {1, 2, 3, 7, 12, 13, 32, 40, 41, 72}) {
        auto x = ref::random(n, n), z = ref::random(n, n + 1);
        for (Index level : {0, 1}) {
            Config c;
            c.central_levels = level;
            Plan p(n, c, s);
            auto [a, b] = p.reversible(x, z);
            worst = std::max({worst, ref::check(a, ref::dft(x), 1.e-8, "reversible A"),
                              ref::check(b, ref::dft(z), 1.e-8, "reversible B")});
        }
    }
    std::cout << "two inputs restored, max error=" << worst
              << ", sign projections=" << s.sign_projections << std::endl;
    for (auto mode :
         {dyadic::Mode::Cells, dyadic::Mode::Folded, dyadic::Mode::Shared, dyadic::Mode::Stream}) {
        Config c;
        c.dyadic.mode = mode;
        c.dyadic.explicit_leaf = true;
        Index n = 41;
        Stats run;
        Plan p(n, c, run);
        run = {};
        auto x = ref::random(n);
        double e = ref::check(p(x), ref::dft(x), 1.e-9);
        need(run.dyadic.pairs, "paired path absent");
        std::cout << "n=" << n << " mode=" << int(mode) << " e=" << e << " " << p.describe()
                  << std::endl;
        if (mode == dyadic::Mode::Cells)
            need(run.dyadic.corrected_passes && run.dyadic.g.cell.directions &&
                     run.dyadic.base.sorting_batches && run.dyadic.base.cube_passes &&
                     run.dyadic.work_swaps,
                 "missing cells");
    }
    for (Index n : {72, 143, 256, 729, 1001}) {
        Stats run;
        Config c;
        c.good_first = true;
        c.central_levels = 0;
        if (n < 200)
            c.dyadic.mode = dyadic::Mode::Folded;
        Plan p(n, c, run);
        auto x = ref::random(n);
        auto e = ref::check(p(x), ref::dft(x), 1.e-9);
        if (n == 72)
            need(run.dyadic.g.max_depth >= 2, "nontrivial G correction absent");
        std::cout << p.describe() << " e=" << e << std::endl;
    }
    for (Index n : {6, 12, 20, 72, 143}) {
        Config c;
        c.good_first = true;
        c.central_levels = 0;
        if (n == 72)
            c.dyadic.mode = dyadic::Mode::Folded;
        Plan p(n, c, s);
        auto x = ref::random(4 * n, n + 5);
        auto out = p.four_copies(x);
        for (Index h = 0; h < 4; h++)
            ref::check(ref::block(out, h, n), ref::dft(ref::block(x, h, n)), 2.e-9);
    }
    std::cout << "PASS cyclic and reversible block action\n";
}
