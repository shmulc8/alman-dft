#include "alman/walsh.hpp"
#include "reference.hpp"
using namespace alman;
int main() {
    walsh::Stats s;
    for (Index bits = 1; bits <= 10; bits++) {
        auto x = ref::random(Index(1) << bits, bits);
        Vec y(x.size()), z(x.size());
        for (Index i = 0; i < x.size(); i++)
            for (Index j = 0; j < x.size(); j++) {
                if ((i & j) == j)
                    z[i] += x[j];
                y[i] += (std::popcount(i & j) & 1) ? -x[j] : x[j];
            }
        for (Index h = 1; h <= bits; h++)
            for (Index c = 0; c < h; c++)
                for (bool audit : {false, true}) {
                    if (audit && bits > 5)
                        continue;
                    ref::check(walsh::subset(x, s, {h, c, audit}), z, 1e-10);
                    ref::check(walsh::hadamard(x, s, {h, c, audit}), y, 1e-10);
                }
    }
    for (Shape dims : std::vector<Shape>{{1}, {2, 4, 8}, {2, 1, 2}, {4, 4}, {8, 2}, {32}}) {
        auto x = ref::random(volume(dims));
        for (bool audit : {false, true})
            ref::check(walsh::synchronized(x, dims, s, {2, 0, audit}), ref::tensor(x, dims));
    }
    need(s.explicit_shears && s.sorting_batches && s.sparse_calls && s.sync_steps && s.sync_cubes,
         "missing interval path");
    std::cout << "PASS §4 all intervals, §7.3 synchronized, B.3 batches=" << s.sorting_batches
              << " sparse=" << s.sparse_calls << "\n";
}
