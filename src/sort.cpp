#include "alman/types.hpp"
#include "alman/sort.hpp"

#include <bit>
#include <complex>
#include <limits>
#include <stdexcept>

namespace alman::sorting {
namespace {

void check_shape(std::size_t bits, std::size_t cut, const Vec& x) {
    if (bits >= std::numeric_limits<std::size_t>::digits)
        throw std::invalid_argument("bits is too large for size_t indexing");
    const std::size_t d = std::size_t{1} << bits;
    if (x.size() != d)
        throw std::invalid_argument("x.size() must equal 2^bits");
    if (cut > bits + 1)
        throw std::invalid_argument("cut must be at most bits+1");
}

// The circuit is the implicit contraction of the Appendix-B sorted diagonal.
// A Mobius pass changes from subset coordinates to columns of Z; masking the
// weight>=cut columns is the sorted diagonal; a zeta pass restores original
// coordinates.  No Z, inverse Z, or coefficient matrix is materialized.
void zeta(Vec& a, std::size_t bits, std::size_t& gates) {
    const std::size_t d = a.size();
    for (std::size_t bit = 0; bit < bits; ++bit) {
        const std::size_t step = std::size_t{1} << bit;
        for (std::size_t base = 0; base < d; base += 2 * step)
            for (std::size_t j = 0; j < step; ++j) {
                a[base + step + j] += a[base + j];
                ++gates;
            }
    }
}

void mobius(Vec& a, std::size_t bits, std::size_t& gates) {
    const std::size_t d = a.size();
    for (std::size_t bit = 0; bit < bits; ++bit) {
        const std::size_t step = std::size_t{1} << bit;
        for (std::size_t base = 0; base < d; base += 2 * step)
            for (std::size_t j = 0; j < step; ++j) {
                a[base + step + j] -= a[base + j];
                ++gates;
            }
    }
}

} // namespace

Vec low(std::size_t bits, std::size_t cut, const Vec& x, Stats& stats) {
    check_shape(bits, cut, x);
    stats = Stats{bits, cut, x.size(), 0, x.size(), true};
    Vec a = x;
    // Z^{-1} first (Möbius), then diagonal mask, then Z: I-B=Z L Z^{-1}.
    mobius(a, bits, stats.gates);
    for (std::size_t mask = 0; mask < a.size(); ++mask) {
        if (static_cast<std::size_t>(std::popcount(mask)) >= cut)
            a[mask] = {0.0, 0.0};
    }
    zeta(a, bits, stats.gates);
    return a;
}

namespace {
// In the spatial basis T_i is [[0,0],[-1,1]]. For Y, rows with
// i absent impose (AY)_i=0. For Z, rows with i present impose
// (AZ)_i(S)=(AZ)_i(S\i). Process S in increasing integer order.
struct Cauchy {
    Shape rows;
    Index first;
    std::vector<double> inv, a;
    Shape poles;
    double dx(Index i, Index j) const {
        return 2. * double(i) - 2. * double(poles[j]) - 1.;
    }
    Cauchy(Index n, Shape selected, Index offset) : rows(std::move(selected)), first(offset) {
        // Interlace the unknown columns to avoid putting a Cauchy
        // prefix entirely at one end of the nodes.
        Index bits = std::bit_width(n - 1);
        for (Index z = 0; z < (Index(1) << bits); z++) {
            Index p = 0;
            for (Index b = 0; b < bits; b++)
                p = 2 * p + ((z >> b) & 1);
            if (p < n)
                poles.push_back(p);
        }
        const Index k = rows.size();
        for (auto i : rows)
            for (Index j = 0; j < n; j++)
                a.push_back(1. / dx(i, j));
        // Interpolate the numerator of sum z_j/(X-y_j) at x_i
        // and take residues at the missing poles.
        for (Index j = first; j < first + k; j++)
            for (Index i : rows) {
                double v = 1;
                for (Index d = first; d < first + k; d++) {
                    v *= dx(i, d);
                    if (d != j)
                        v /= 2. * (double(poles[j]) - double(poles[d]));
                }
                for (Index o : rows)
                    if (o != i)
                        v *= -dx(o, j) / (2. * (double(i) - double(o)));
                inv.push_back(v);
            }
    }
    void solve(C* line, Index n, const C* lower, Index pitch, Stats& st) const {
        Index k = rows.size();
        Vec b(k);
        for (Index q = 0; q < k; q++) {
            auto i = rows[q];
            for (Index j = 0; j < n; j++) {
                C term = lower ? *(lower + j - (Index(1) << i) * pitch) : C{};
                if (j < first || j >= first + k)
                    term -= line[j];
                b[q] += term * a[q * n + j];
                ++st.gates;
            }
        }
        for (Index v = 0; v < k; v++) {
            C value = 0;
            for (Index q = 0; q < k; q++)
                value += inv[v * k + q] * b[q];
            line[first + v] = value;
            st.gates += k;
        }
    }
};
}
Vec batch(Index n, const Vec& x, Stats& st) {
    need(n >= 1 && n <= 8, "B.3 explicit batch supports 1..8 bits");
    const Index d = Index(1) << n, pitch = n * (2 * n - 1);
    need(x.size() == n * n * d, "bad sorting batch");
    Vec z(d * pitch), out(x.size());
    st = Stats{n, 0, x.size(), 0, z.size() + pitch + out.size(), false};
    for (Index mask = 0; mask < d; mask++) {
        Shape on, off;
        for (Index i = 0; i < n; i++)
            ((mask >> i) & 1 ? on : off).push_back(i);
        const Index r = on.size();
        Cauchy ysolve(n, off, r), zsolve(n, on, 0);
        Vec y(pitch);
        C* local = z.data() + mask * pitch;
        // For each s solve when the first dependent coordinate is due.
        // Future free coordinates remain zero. Complete Z even past time n,
        // since a later spatial mask may read its solution.
        // The first dependent slot may be at a negative time while
        // others in the same Z list are already in range. Lower masks
        // can contribute a nonzero right-hand side even then.
        for (Index k = 0; k + 1 < r; k++) {
            auto ptr = local + k * n;
            zsolve.solve(ptr, n, ptr, pitch, st);
            for (Index i = k + 1; i < r; i++)
                ptr[i] = {};
        }
        for (Index t = 0; t < 2 * n - 1; t++) {
            if (r < n && t < n)
                ysolve.solve(y.data() + (t + n - 1 - r) * n, n, nullptr, pitch, st);
            if (r > 0 && t + r - 1 < 2 * n - 1) {
                auto ptr = local + (t + r - 1) * n;
                zsolve.solve(ptr, n, ptr, pitch, st);
            }
            if (t >= n)
                continue;
            for (Index i = 0; i < n; i++) {
                auto j = (t * n + i) * d + mask;
                C& yy = y[(t + n - 1 - i) * n + i];
                C& zz = local[(t + i) * n + i];
                if (i < r)
                    yy = x[j] - zz;
                else
                    zz = x[j] - yy;
                out[j] = yy;
            }
        }
    }
    return out;
}
Vec low_via_sorting(Index n, Index cut, const Vec& x, Stats& st) {
    check_shape(n, cut, x);
    need(n <= 8, "explicit sorting guard");
    if (cut == 0 || cut > n) {
        st = {n, cut, x.size(), 0, x.size(), false};
        return cut ? x : Vec(x.size());
    }
    Vec input(n * n * x.size());
    const Index start = (cut - 1) * x.size();
    std::copy(x.begin(), x.end(), input.begin() + start);
    auto y = batch(n, input, st);
    st.cut = cut;
    Vec out = x;
    for (Index j = 0; j < x.size(); j++)
        out[j] -= y[start + j];
    return out;
}
} // namespace alman::sorting
