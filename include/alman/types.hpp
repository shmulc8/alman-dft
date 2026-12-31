#pragma once
#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace alman {
using C = std::complex<double>;
using Vec = std::vector<C>;
using Index = std::size_t;
using Shape = std::vector<Index>;
using Transform = std::function<Vec(const Vec&)>;

inline void need(bool cond, const char* message) {
    if (!cond)
        throw std::invalid_argument(message);
}
inline Index checked_mul(Index a, Index b, Index limit = std::numeric_limits<Index>::max()) {
    if (b && a > limit / b)
        throw std::length_error("product exceeds size budget");
    return a * b;
}
inline Index volume(const Shape& s, Index limit = std::numeric_limits<Index>::max()) {
    Index n = 1;
    for (auto a : s) {
        need(a > 0, "zero order");
        n = checked_mul(n, a, limit);
    }
    return n;
}
inline Index mod(std::int64_t k, Index n) {
    auto r = k % static_cast<std::int64_t>(n);
    return r < 0 ? static_cast<Index>(r + static_cast<std::int64_t>(n)) : static_cast<Index>(r);
}
// Forward sign with exact quadrant constants.
inline C root(std::int64_t k, Index n) {
    need(n && n <= Index(1) << 31, "root order");
    Index j = mod(k, n);
    if ((4 * j) % n == 0) {
        constexpr C turn[4] = {{1, 0}, {0, -1}, {-1, 0}, {0, 1}};
        return turn[(4 * j) / n];
    }
    double angle =
        -2. * std::numbers::pi * (j > n / 2 ? (double(j) - double(n)) : double(j)) / double(n);
    return {std::cos(angle), std::sin(angle)};
}
inline void axpy(Vec& dst, const Vec& src, C coefficient = 1.0) {
    need(dst.size() == src.size(), "addition shape");
    for (Index i = 0; i < src.size(); ++i)
        dst[i] += coefficient * src[i];
}
inline Vec row_inverse(const Vec& y) {
    auto n = y.size();
    Vec out(n);
    for (Index i = 0; i < n; i++)
        out[i] = y[i ? n - i : 0] / double(n);
    return out;
}
inline double relative_error(const Vec& result, const Vec& target) {
    need(result.size() == target.size(), "error shape");
    long double e = 0, n = 0;
    for (Index i = 0; i < result.size(); ++i) {
        auto r = result[i] - target[i];
        e += (long double)r.real() * r.real() + (long double)r.imag() * r.imag();
        n += (long double)target[i].real() * target[i].real() +
             (long double)target[i].imag() * target[i].imag();
    }
    return double(std::sqrt(n ? e / n : e));
}
}
