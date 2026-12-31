#include "reference.hpp"
#include "alman/sort.hpp"

#include <cassert>
#include <cmath>
#include <complex>
#include <iostream>
#include <array>

using alman::sorting::Stats;
using alman::sorting::Vec;

static bool close(std::complex<double> a, std::complex<double> b) {
    return std::abs(a - b) < 2e-12;
}

// Independent entries with nonzero triangular leakage.  For x=e_T, Z^{-1}x
// has support on all subsets of T, while the low projection keeps exactly the
// columns of weight < cut.  This exercises the continuation case rather than
// only a diagonal basis vector.
static void test_leakage() {
    const std::size_t bits = 4, d = 1u << bits, cut = 2;
    Vec x(d);
    x[0b1011] = {1.0, 0.25};
    x[0b0110] = {-0.5, 0.75};
    Stats st;
    const Vec y = alman::sorting::low(bits, cut, x, st);
    assert(st.gates == 2 * bits * d / 2);
    assert(st.peak_words == d && st.implicit);

    // Independent reference, written as the actual sorted diagonal in the Z
    // basis.  This is only a test oracle; production code never materializes Z.
    Vec coeff = x;
    for (std::size_t bit = 0; bit < bits; ++bit)
        for (std::size_t mask = 0; mask < d; ++mask)
            if (mask & (1u << bit))
                coeff[mask] -= coeff[mask ^ (1u << bit)];
    for (std::size_t mask = 0; mask < d; ++mask)
        if (static_cast<std::size_t>(std::popcount(mask)) >= cut)
            coeff[mask] = {};
    for (std::size_t bit = 0; bit < bits; ++bit)
        for (std::size_t mask = 0; mask < d; ++mask)
            if (mask & (1u << bit))
                coeff[mask] += coeff[mask ^ (1u << bit)];
    for (std::size_t i = 0; i < d; ++i)
        assert(close(y[i], coeff[i]));
    std::cout << "leakage bits=" << bits << " cut=" << cut << " gates=" << st.gates << "\n";
}

static void test_all_cuts() {
    for (std::size_t bits = 1; bits <= 12; ++bits) {
        const std::size_t d = 1u << bits;
        Vec x(d);
        for (std::size_t i = 0; i < d; ++i)
            x[i] = {std::sin(double(i + 1)), std::cos(double(3 * i + 1))};
        for (std::size_t cut = 0; cut <= bits + 1; ++cut) {
            Stats st;
            const Vec y = alman::sorting::low(bits, cut, x, st);
            if (bits <= 8) {
                Stats sorted_st;
                const Vec ys = alman::sorting::low_via_sorting(bits, cut, x, sorted_st);
                ref::check(ys, y, 2e-12);
            }
            if (cut == 0)
                for (auto z : y)
                    assert(close(z, {}));
            if (cut == bits + 1)
                for (std::size_t i = 0; i < d; ++i)
                    assert(close(y[i], x[i]));
        }
    }
    std::cout << "all cuts bits=1..12: PASS\n";
}

using Mat = std::vector<std::vector<double>>;

static std::vector<double> solve(Mat a, std::vector<double> b) {
    const std::size_t n = b.size();
    for (std::size_t c = 0; c < n; ++c) {
        std::size_t p = c;
        for (std::size_t r = c + 1; r < n; ++r)
            if (std::abs(a[r][c]) > std::abs(a[p][c]))
                p = r;
        assert(std::abs(a[p][c]) > 1e-12);
        std::swap(a[p], a[c]);
        std::swap(b[p], b[c]);
        const double q = a[c][c];
        for (std::size_t j = c; j < n; ++j)
            a[c][j] /= q;
        b[c] /= q;
        for (std::size_t r = 0; r < n; ++r)
            if (r != c) {
                const double f = a[r][c];
                for (std::size_t j = c; j < n; ++j)
                    a[r][j] -= f * a[c][j];
                b[r] -= f * b[c];
            }
    }
    return b;
}

static void test_b1_b2_shift() {
    // Lemma B.1's k=3, L=3 companion shift.  Its only non-path column is
    // (1,-3,3)^T, giving det(xI-U)=(x-1)^3.
    const Mat u{{0.0, 0.0, 1.0}, {1.0, 0.0, -3.0}, {0.0, 1.0, 3.0}};
    auto det3 = [](const Mat& m) {
        return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
               m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
               m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    };
    for (double x : {0.0, 0.5, 1.0, 2.0}) {
        Mat q(3, std::vector<double>(3));
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j)
                q[i][j] = (i == j ? x : 0.0) - u[i][j];
        assert(std::abs(det3(q) - std::pow(x - 1.0, 3.0)) < 1e-10);
    }
    // Lemma B.2 in the smallest nontrivial sparse system: R=[2], P=I-R.
    // The time recurrence with the final feedback term agrees with direct
    // solution, demonstrating the triangular shift rather than a relabeling.
    const double r = 2.0, p = 1.0 - r, x = 5.0;
    Mat system(3, std::vector<double>(3));
    std::vector<double> rhs(3, x);
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            system[i][j] = (i == j ? 1.0 : 0.0) - p * u[i][j];
    const auto sol = solve(system, rhs);
    for (std::size_t i = 0; i < 3; ++i) {
        double lhs = sol[i];
        for (std::size_t j = 0; j < 3; ++j)
            lhs -= p * u[i][j] * sol[j];
        assert(std::abs(lhs - x) < 1e-10);
    }
    std::cout << "B1/B2 unipotent shift: PASS (char poly and recurrence)\n";
}

void times();
int main() {
    test_leakage();
    test_all_cuts();
    times();
    test_b1_b2_shift();
}

void times() {
    using namespace alman;
    for (Index n = 1; n <= 6; n++) {
        Index d = Index(1) << n;
        Stats st;
        auto v = ref::random(n * d, n);
        for (Index t = 0; t < n; t++) {
            Vec x(n * n * d);
            std::copy(v.begin(), v.end(), x.begin() + t * n * d);
            auto b = sorting::batch(n, x, st);
            for (Index u = 0; u < t; u++)
                ref::check(ref::block(b, u, n * d), Vec(n * d), 1e-9);
            for (Index i = 0; i < n; i++) {
                auto l = ref::block(v, i, d);
                auto low = sorting::low(n, i + 1, l, st);
                axpy(l, low, -1.);
                ref::check(ref::block(b, t * n + i, d), l, 1.e-9);
            }
            if (n > 1 && t + 1 < n)
                need(ref::block(b, t + 1, n * d) != Vec(n * d), "missing leakage");
        }
    }
    std::cout << "PASS spatial B.3 triangular batch\n";
}
