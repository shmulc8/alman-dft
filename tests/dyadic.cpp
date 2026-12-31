#include "alman/dyadic.hpp"
#include "reference.hpp"
using namespace alman;
using namespace alman::dyadic;
int main() {
    for (auto mode : {Mode::Stream, Mode::Shared, Mode::Folded, Mode::Cells}) {
        Stats st;
        Config cfg{mode, 0, false, true, true};
        double worst = 0;
        for (auto orders : std::vector<Shape>{{2}, {4}, {2, 2}, {4, 2}, {8}, {2, 2, 2}, {4, 4}}) {
            if (mode == Mode::Cells && volume(orders) > 4)
                continue;
            if (mode == Mode::Folded && volume(orders) > 8)
                continue;
            Shape dims;
            for (auto m : orders) {
                dims.push_back(m);
                dims.push_back(m);
            }
            Pairs plan(orders, cfg, st);
            auto dirty = ref::random(plan.batch_words(), plan.plane());
            auto input = ref::block(dirty, 0, plan.plane());
            auto y = plan.batch(dirty);
            auto target = ref::tensor(dirty, dims);
            auto e = ref::check(y, target, 1e-9);
            worst = std::max(worst, e);
            auto want = ref::block(target, 0, plan.plane());
            ref::check(plan.apply(input), want, 1e-9);
            Vec dst;
            plan.apply_into(input, dst);
            ref::check(dst, want, 1e-9);
            plan.apply_into(input, input);
            ref::check(input, want, 1e-9);
            if ((mode == Mode::Cells || mode == Mode::Folded) && orders == Shape{2}) {
                cfg.correct = false;
                auto z = Pairs(orders, cfg, st).batch(dirty);
                auto leak = relative_error(z, target);
                std::cout << "uncorrected error=" << leak << " corrected=" << e << std::endl;
                need(leak > 1.e-4, "leakage control failed");
                cfg.correct = true;
            }
        }
        if (mode != Mode::Cells) {
            for (auto dims :
                 std::vector<Shape>{{1}, {4, 2, 8, 2}, {2, 2, 2, 2}, {4, 2, 4}, {8, 4, 2}}) {
                auto input = ref::random(volume(dims));
                ref::check(tensor(input, dims, cfg, st), ref::tensor(input, dims), 1.e-9);
            }
            if (mode != Mode::Stream) {
                cfg.rows = 1;
                auto x = ref::random(16);
                ref::check(Pairs({2, 2}, cfg, st).apply(x), ref::tensor(x, {2, 2, 2, 2}));
            }
        }
        std::cout << "mode=" << int(mode) << " error=" << worst << " shifts=" << st.shifts
                  << " G=" << st.g.levels << " corrected=" << st.corrected_passes
                  << " rows=" << st.row_calls << " explicit=" << st.g.cell.physical_phases
                  << std::endl;
    }
    for (Index m : {2, 4, 8, 16, 32, 64}) {
        auto x = ref::random(m * m, m);
        Stats st;
        Config f;
        f.mode = Mode::Folded;
        f.stripe_words = 0;
        for (bool correct : {true, false}) {
            f.correct = correct;
            f.stripe_words = 0;
            auto full = Pairs({m}, f, st).apply(x);
            f.stripe_words = 3 * m;
            auto stripe = Pairs({m}, f, st).apply(x);
            ref::check(stripe, full, 1e-10, "stripes");
            if (correct)
                ref::check(stripe, ref::tensor(x, {m, m}), 1e-11);
        }
        ref::check(Pairs({m}, {}, st).apply(x), ref::tensor(x, {m, m}));
    }
    // A displaced impulse has a known phase at every bin. Exercise both
    // parities of the fused center stage and both storage conventions.
    for (Index m : {16, 32, 128, 256, 512}) {
        Stats stats;
        Pairs plan({m}, {}, stats);
        Vec x(m * m), expected(m * m), out;
        const Index a = m / 2 + 1, b = m - 3;
        x[a + m * b] = C(.5, -1.);
        for (Index j = 0; j < m * m; j++)
            expected[j] = x[a + m * b] * root((j % m) * a + (j / m) * b, m);
        plan.apply_into(x, out);
        ref::check(out, expected, 1e-11, "translated impulse");
        plan.apply_into(x, x);
        ref::check(x, expected, 1e-11, "in-place impulse");
        std::fill(x.begin(), x.end(), C{});
        plan.apply_into(x, out);
        ref::check(out, x, 0., "zero input");
    }
    std::cout << "PASS signed W controls, row schedules, mixed and simultaneous axes\n";
}
