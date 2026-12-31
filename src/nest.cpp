#include "alman/nest.hpp"
#include "alman/short.hpp"
namespace alman::nest {
namespace {
// In the address x, work w plane, exchange x and w by three XORs.
// Only the middle XOR changes an external index.
Vec exchange(Vec a, Index m, Stats& st) {
    auto inner = [&](Vec& x) {
        for (Index u = 0; u < m; u++)
            for (Index w = 0; w < m; w++)
                if ((w ^ u) > w)
                    std::swap(x[u + m * w], x[u + m * (w ^ u)]);
    };
    inner(a);
    auto flip = [&](Index mask, const Vec& x) {
        Vec y(x.size());
        for (Index w = 0; w < m; w++)
            for (Index u = 0; u < m; u++)
                y[(u ^ (w & mask)) + m * w] = x[u + m * w];
        return y;
    };
    shorts::Stats counters;
    a = shorts::product(std::bit_width(m) - 1, a, flip, counters);
    st.short_shears += counters.shears;
    inner(a);
    ++st.swaps;
    return a;
}
}
Vec apply(Index m, const std::vector<Vec>& matrices, Vec x, Stats& st) {
    need(std::has_single_bit(m) && m >= 2 && m <= 16, "explicit register order");
    Index n = 1;
    for (auto& a : matrices) {
        need(a.size() == m * m, "expected square matrix");
        n = checked_mul(n, m, (Index(1) << 20) / m);
    }
    need(x.size() == n * m, "work-register shape");
    st.work_order = m;
    // At these widths the Appendix-A deviation threshold is larger
    // than every possible deviation. The first maximum is at entry.
    // Thus V_1 is identity and nesting executes U_i in reverse order.
    Index pitch = n;
    for (auto it = matrices.rbegin(); it != matrices.rend(); ++it) {
        ++st.factors;
        pitch /= m;
        for (Index j = 0; j < n; j++)
            if ((j / pitch) % m == 0) {
                Vec a(m * m), b(m * m);
                for (Index u = 0; u < m; u++)
                    for (Index w = 0; w < m; w++)
                        a[u + m * w] = x[j + u * pitch + w * n];
                a = exchange(std::move(a), m, st);
                for (Index u = 0; u < m; u++)
                    for (Index r = 0; r < m; r++)
                        for (Index c = 0; c < m; c++)
                            b[u + m * r] += (*it)[r * m + c] * a[u + m * c];
                b = exchange(std::move(b), m, st);
                for (Index u = 0; u < m; u++)
                    for (Index w = 0; w < m; w++)
                        x[j + u * pitch + w * n] = b[u + m * w];
            }
    }
    return x;
}
} // namespace alman::nest
