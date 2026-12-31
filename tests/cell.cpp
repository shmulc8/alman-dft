#include "alman/cell.hpp"
#include "reference.hpp"
using namespace alman;
int main() {
    cell::Stats s;
    for (Index m : {2, 3, 4, 5, 8}) {
        cell::Pair pair(m, ref::dft, s);
        auto x = ref::random(m * m, m);
        auto dirty = ref::random(pair.physical_size(), m * 3);
        double worst = 0;
        for (int p : {-2, -1, 0, 1, 3}) {
            auto y = ref::phase(x, m, p);
            ref::check(pair.folded(x, p), y);
            ref::check(pair.physical(x, p), y);
            for (bool erase : {false, true}) {
                auto z = pair.project(x, p, erase, false);
                ref::check(pair.project(x, p, erase, true), z);
            }
            auto actual = pair.triple(dirty, p);
            auto target = ref::phase(dirty, m, p);
            worst = std::max(worst, ref::check(actual, target));
            auto shift = pair.displacement(dirty, {0, 1, -1}, p);
            ref::check(pair.displacement(shift, {0, -1, 1}, p), dirty);
        }
        Vec xx = ref::random(2 * m * m);
        for (int p : {-3, -2, -1, 0, 1, 2, 3, 4}) {
            ref::check(pair.folded(xx, p, true), pair.physical(xx, p, true), 1.e-10, "dual K");
            for (bool erase : {false, true})
                ref::check(pair.project(xx, p, erase, false, true),
                           pair.project(xx, p, erase, true, true), 1.e-10,
                           erase ? "dual E" : "dual C");
        }
        auto yy = pair.physical(xx, 1, true);
        auto y = ref::phase(xx, m, 1);
        ref::check(ref::block(yy, 0, pair.n), ref::block(y, 0, pair.n));
        need(relative_error(yy, y) > 1.e-3, "missing triangular leakage");
        std::fill_n(xx.begin(), pair.n, C{});
        ref::check(pair.physical(xx, 1, true), ref::phase(xx, m, 1));
        std::cout << "dirty order=" << m << " words=" << dirty.size() << " worst=" << worst << "\n";
    }
    try {
        cell::Pair(32, ref::dft, s).physical_size();
        return 1;
    } catch (const std::length_error&) {
    }
    std::cout << "PASS cell, E.2 projections, E.3, folded map, dirty restoration\n";
}
