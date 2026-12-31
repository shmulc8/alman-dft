#include "alman/nest.hpp"
#include "reference.hpp"
using namespace alman;
int main() {
    for (Index m : {2, 4, 8, 16}) {
        for (Index count : {1, 2}) {
            Index n = count == 1 ? m : m * m;
            auto x = ref::random(n * m, n), y = x;
            Index pitch = 1;
            std::vector<Vec> factors;
            for (Index t = 0; t < count; t++) {
                auto a = ref::random(m * m, m + t);
                factors.push_back(a);
                y = ref::axis(y, m, pitch, [&](const Vec& v) {
                    Vec w(m);
                    for (Index i = 0; i < m; i++)
                        for (Index j = 0; j < m; j++)
                            w[i] += a[i * m + j] * v[j];
                    return w;
                });
                pitch *= m;
            }
            nest::Stats s;
            ref::check(nest::apply(m, factors, x, s), y);
            need(s.short_shears && s.factors == count && s.swaps == 2 * count * n / m,
                 "empty register path");
        }
    }
    std::cout << "PASS F.1 on every dirty work-register label\n";
}
