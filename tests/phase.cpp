#include "alman/phase.hpp"
#include "reference.hpp"
#include <map>
using namespace alman;
using namespace alman::phase;
static void padding() {
    using Key = std::vector<Index>;
    for (Index t = 1; t <= 3; t++)
        for (Index q = t; q <= 5; q++)
            for (Index e = 0; e <= 1; e++) {
                auto coeffs = [&](Index n) {
                    std::map<Key, double> p;
                    for (auto term : majority::polynomial(n, n + 2 * e)) {
                        Key monomial;
                        for (auto v : term.variables)
                            if (v.column < t)
                                monomial.push_back(v.row * t + v.column);
                        p[monomial] += term.coefficient.value();
                    }
                    std::erase_if(p, [](auto& a) { return a.second == 0; });
                    return p;
                };
                need(coeffs(t) == coeffs(q), "padding contraction failed");
            }
}
static void gamma() {
    Stats s;
    auto shift = [](int b) {
        return [=](Vec x) {
            std::rotate(x.begin(), x.begin() + b, x.end());
            return x;
        };
    };
    std::vector<Transform> l = {shift(0), shift(2), shift(3)}, r = {shift(1), shift(3)};
    std::vector<Edge> w = {{0, 0, shift(1)}, {2, 1, shift(3)}, {0, 1, shift(0)}, {2, 1, shift(1)}};
    auto x = ref::random(32 * 8, 32);
    auto y = match(x, w, l, r, s, true);
    for (Index j = 0; j < 32; j++) {
        auto a = ref::block(x, j, 8);
        Vec b(8);
        for (auto& v : w)
            axpy(b, v.map(l[v.left](r[v.right](a))));
        ref::check(ref::block(y, j, 8), b);
        ref::check(match(a, w, l, r, s, false), b);
    }
    need(s.gamma_edges && s.matched_products, "empty gamma test");
}
static void one_column_equivalence() {
    // Test the entire lower copy, before any Delta correction. A correct
    // final DFT alone would miss errors common to the two correction calls.
    double worst = 0;
    for (Index m : {2, 4, 8, 16, 32}) {
        auto x = ref::random(2 * m * m, m);
        auto mixed = ref::axis(x, m, m);
        Stats s;
        Network general({m}, ref::dft, {false, false, 1, true}, s);
        Network fused({m}, ref::dft, {false, false, 1, true, true}, s);
        for (int p = -int(m); p <= int(m); ++p) {
            auto expected = ref::axis(general.powers(x, {p}), m, m);
            auto got = fused.powers(mixed, {p});
            worst = std::max(worst, ref::check(got, expected, 1.e-11, "one-column derivative"));
            if (m <= 4) {
                Network physical({m}, ref::dft, {true, false, 1, true}, s);
                ref::check(got, ref::axis(physical.powers(x, {p}), m, m), 1.e-11, "literal cells");
            }
            if (m >= 4) {
                Index start = m / 2 - 1, count = 3;
                auto crop = [&](const Vec& v) {
                    Vec stripe;
                    for (Index off : {Index(0), m * m}) {
                        auto b = v.begin() + off + start * m;
                        stripe.insert(stripe.end(), b, b + count * m);
                    }
                    return stripe;
                };
                Network partial({m}, ref::dft, {false, false, 1, true, true, start, count}, s);
                ref::check(partial.powers(crop(mixed), {p}), crop(expected), 1.e-11,
                           "partial derivative");
            }
        }
        need(s.fused_levels, "one-column recurrence was not used");
    }
    std::cout << "one-column derivatives, max error=" << worst << "\n";
}
int main() {
    one_column_equivalence();
    padding();
    gamma();
    for (Index m : {2, 4, 8, 16, 32, 64}) {
        for (bool explicit_cells : {false, true}) {
            if (m > 8 && explicit_cells)
                continue;
            Stats s;
            Network net({m}, ref::dft, {explicit_cells, false, 1}, s);
            auto x = ref::random(m * m, m);
            double err = 0;
            for (int p : {-1, 1, 2, 3, 4}) {
                auto y = net.powers(x, {p});
                err = std::max(err, ref::check(y, ref::phase(x, m, p), 1e-10));
            }
            std::cout << "m=" << m << " explicit=" << explicit_cells << " depth=" << s.max_depth
                      << " max_error=" << err << " main=" << s.main_terms
                      << " err=" << s.erasure_terms << "\n";
            need(s.max_depth == Index(std::bit_width(m) - 1) && s.main_terms && s.erasure_terms,
                 "missing G levels");
        }
    }
    auto x = ref::random(64);
    Stats s;
    for (bool literal : {false, true}) {
        for (bool expand : {false, true}) {
            Network n({4, 2}, ref::dft, {literal, expand, 1}, s);
            auto target = ref::phase(x, 4, -1);
            target = ref::axis(std::move(target), 4, 16,
                               [](const Vec& v) { return ref::phase(v, 2, 1); });
            ref::check(n.powers(x, {-1, 1}), target);
            ref::check(n.apply(x, {{-1, 1}}), target);
            ref::check(n.apply(x, {{1, 1}, {2, 0}}), target);
        }
    }
    for (Index e : {0, 2}) {
        Network n({4}, ref::dft, {false, false, e}, s);
        auto a = ref::random(16);
        ref::check(n.powers(a, {1}), ref::phase(a, 4, 1));
    }
    std::cout << "PASS G, padding, mixed lists, gamma on dirty labels\n";
}
