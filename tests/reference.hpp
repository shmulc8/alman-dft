#pragma once
#include "alman/types.hpp"
#include <random>
#include <iostream>
namespace ref {
using namespace alman;
inline Vec random(Index n, Index seed = 17) {
    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<double> d(-1, 1);
    Vec r(n);
    for (auto& z : r)
        z = {d(gen), d(gen)};
    return r;
}
inline Vec dft(const Vec& x) {
    Vec y(x.size());
    for (Index a = 0; a < x.size(); a++) {
        for (Index b = 0; b < x.size(); b++) {
            long double t = -2 * std::numbers::pi_v<long double> * ((a * b) % x.size()) / x.size();
            y[a] += x[b] * C{double(std::cos(t)), double(std::sin(t))};
        }
    }
    return y;
}
inline Vec axis(Vec x, Index m, Index stride, const Transform& transform = dft) {
    for (Index j = 0; j < x.size(); j += stride * m)
        for (Index i = 0; i < stride; i++) {
            Vec one(m);
            for (Index t = 0; t < m; t++)
                one[t] = x[j + i + t * stride];
            one = transform(one);
            for (Index t = 0; t < m; t++)
                x[j + i + t * stride] = one[t];
        }
    return x;
}
inline Vec tensor(Vec x, const Shape& dims) {
    Index stride = 1;
    for (auto m : dims) {
        x = axis(std::move(x), m, stride);
        stride *= m;
    }
    return x;
}
inline Vec phase(Vec x, Index m, int p) {
    x = tensor(std::move(x), {m, m});
    for (Index j = 0; j < x.size(); j++) {
        x[j] *= root(std::int64_t(p) * std::int64_t((j % m) * (j / m % m)), m);
    }
    auto inv = [](const Vec& x) { return row_inverse(dft(x)); };
    return axis(axis(std::move(x), m, 1, inv), m, m, inv);
}
inline double check(const Vec& a, const Vec& b, double tol = 1e-11, const char* msg = "mismatch") {
    double e = relative_error(a, b);
    if (!(e <= tol)) {
        std::cerr << msg << " e=" << e << " n=" << a.size() << "\n";
        throw std::runtime_error(msg);
    }
    return e;
}
inline Vec block(const Vec& x, Index j, Index n) {
    need((j + 1) * n <= x.size(), "block bounds");
    return Vec(x.begin() + n * j, x.begin() + n * (j + 1));
}
}
