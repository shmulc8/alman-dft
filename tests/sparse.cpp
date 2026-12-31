#include "alman/sparse.hpp"
#include "reference.hpp"
using namespace alman;
int main() {
    using namespace sparse;
    for (Index n : {1, 2, 3, 4, 7, 12, 32, 65, 1024}) {
        auto x = ref::random(n);
        for (Index t = 1; t <= std::min(n, Index(5)); t++) {
            auto weights = ref::random(n * t, 100 * t + n);
            std::vector<Entry> entries;
            for (Index i = 0; i < n; i++)
                for (Index j = 0; j < t; j++)
                    if ((i + j) % 4 != 2)
                        entries.push_back({i, (i + n - j) % n, weights[t * i + j]});
            entries.push_back({0, 0, 1.});
            entries.push_back({0, 0, -1.});
            Vec target(n);
            for (auto& e : entries)
                target[e.row] += e.value * x[e.col];
            Stats s;
            ref::check(apply(n, entries, x, s, Strategy::Direct), target);
            if (n <= 32) {
                ref::check(apply(n, entries, x, s, Strategy::Cube), target);
                need(s.degree <= t && s.cube_passes == 6 && s.grid_moves == s.degree,
                     "missing cube gates");
            }
        }
    }
    std::cout << "PASS (6.1) address projection and C.1 cube decomposition\n";
}
