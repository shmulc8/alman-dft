#include "alman/rows.hpp"
#include "reference.hpp"
using namespace alman;
int main() {
    for (Index g = 0; g <= 8; g++) {
        for (Index h = 1; h <= 3; h++) {
            auto x = ref::random(h * 3, 1 + g + h);
            auto exact = [](Index i, Vec v) {
                for (Index j = 0; j < v.size(); j++)
                    if ((i + j % 3) % 2)
                        v[j] = -v[j];
                return v;
            };
            auto approx = [&](Index i, const Vec& v) {
                auto y = exact(i, v);
                for (Index j = 3; j < v.size(); j++)
                    y[j] += double(i + 1) * v[j - 3] * .125;
                return y;
            };
            auto sum = [&](rows::Apply fn) {
                return [&, fn](bool rise, Index limit, const rows::Cube& in, rows::Cube& out) {
                    for (Index a = 0; a < in.size(); a++)
                        if (Index(std::popcount(a)) <= limit)
                            for (Index i = 0; i < g; i++) {
                                Index bit = Index(1) << i, b = a ^ bit;
                                if (bool(a & bit) == rise || Index(std::popcount(b)) > limit)
                                    continue;
                                axpy(out[b], fn(i, in[a]));
                            }
                };
            };
            Vec target = x;
            for (Index i = 0; i < g; i++)
                target = exact(i, target);
            rows::Stats st;
            ref::check(rows::product(g, x, exact, st), target);
            ref::check(rows::corrected(g, x, exact, approx, h, st), target);
            st.retained_low = g / 2;
            st.retained_high = g - g / 2;
            ref::check(rows::corrected(g, x, {}, {}, h, st, sum(exact), sum(approx)), target);
            if (g == 1 && h == 2)
                need(relative_error(rows::corrected(g, x, exact, approx, 1, st), target) > 1e-3,
                     "lost leakage");
        }
    }
    rows::Stats st;
    try {
        rows::product(21, Vec(1), {}, st);
        return 1;
    } catch (std::length_error&) {
    }
    st.retained_low = 0;
    st.retained_high = 1;
    try {
        rows::product(4, Vec(1), {}, st);
        return 1;
    } catch (std::invalid_argument&) {
    }
    std::cout
        << "PASS projected and corrected rows, height 1..3, g 0..8, restricted sum callbacks\n";
}
