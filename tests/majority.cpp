#include "alman/majority.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
using namespace alman::majority;
int main() {
    {
        auto p = polynomial(1, 3);
        assert(p.size() == 4);
        bool saw_xyz = false;
        for (const auto& t : p) {
            if (t.variables.size() == 3) {
                saw_xyz = true;
                assert(std::abs(t.coefficient.value() + 0.5) < 1e-12);
            } else
                assert(std::abs(t.coefficient.value() - 0.5) < 1e-12);
        }
        assert(saw_xyz);
    }
    for (std::size_t q = 1; q <= 4; ++q) {
        const std::size_t h = q + 2 * (q / 2);
        auto p = polynomial(q, h);
        assert(!p.empty());
        auto e = expand_one_minus_z(q, h, q / 2);
        assert(std::abs(e.constant.value() - 1.0) < 1e-12);
        assert(e.low_support_terms.empty());
    }
    std::cout << "PASS E.1 exact majority coefficients and erasure support\n";
}
