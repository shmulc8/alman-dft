#pragma once
#include "alman/types.hpp"
#if defined(ALMAN_NEON)
#if !defined(__aarch64__) || !defined(__ARM_NEON) || !defined(__ARM_FEATURE_COMPLEX)
#error "ALMAN_NEON requires an AArch64 target with Armv8.3-A complex arithmetic"
#else
#include <arm_neon.h>
#endif
#endif

namespace alman::dyadic::square_ops {
inline Index reversed(Index x, Index n) {
    Index y = 0;
    for (; n > 1; n /= 2) {
        y = (y << 1) | (x & 1);
        x >>= 1;
    }
    return y;
}
inline C multiply(C a, C b) {
#if defined(__FP_FAST_FMA)
    return {std::fma(a.real(), b.real(), -a.imag() * b.imag()),
            std::fma(a.real(), b.imag(), a.imag() * b.real())};
#else
    return {a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real()};
#endif
}
inline C rot(C a) {
    return {-a.imag(), a.real()};
}
#if defined(ALMAN_NEON) && defined(__ARM_FEATURE_COMPLEX) && defined(__aarch64__) &&               \
    defined(__ARM_NEON)
namespace neon {
// One vector holds the real and imaginary parts of one complex double.
using V = float64x2_t;
inline V load(const C* x) {
    return vld1q_f64(reinterpret_cast<const double*>(x));
}
inline void store(C* x, V value) {
    vst1q_f64(reinterpret_cast<double*>(x), value);
}
inline V product(V x, V y) {
    // Accumulate the imaginary part first, as in the FMA path of multiply().
    auto imaginary = vcmlaq_rot90_f64(vdupq_n_f64(0.0), x, y);
    return vcmlaq_f64(imaginary, x, y);
}
} // namespace neon

template <bool inverse, bool unity>
inline void group4(C* a, C* b, C* c, C* d, Index m, C p, C q, C r) {
    if constexpr (inverse) {
        p = std::conj(p);
        q = std::conj(q);
        r = std::conj(r);
    }
    const auto w1 = neon::load(&p), w2 = neon::load(&q), w3 = neon::load(&r);
    for (Index j = 0; j < m; ++j) {
        auto u = neon::load(a + j), v = neon::load(b + j), s = neon::load(c + j),
             t = neon::load(d + j);
        if constexpr (inverse) {
            if constexpr (!unity) {
                v = neon::product(v, w2);
                s = neon::product(s, w1);
                t = neon::product(t, w3);
            }
            auto a0 = u + v, a1 = u - v, a2 = s + t, a3 = s - t;
            neon::store(a + j, a0 + a2);
            neon::store(b + j, vcaddq_rot90_f64(a1, a3));
            neon::store(c + j, a0 - a2);
            neon::store(d + j, vcaddq_rot270_f64(a1, a3));
        } else {
            auto a0 = u + s, a1 = v + t, a2 = u - s, a3 = v - t;
            auto x = a0 - a1, y = vcaddq_rot270_f64(a2, a3), z = vcaddq_rot90_f64(a2, a3);
            neon::store(a + j, a0 + a1);
            if constexpr (!unity) {
                x = neon::product(x, w2);
                y = neon::product(y, w1);
                z = neon::product(z, w3);
            }
            neon::store(b + j, x);
            neon::store(c + j, y);
            neon::store(d + j, z);
        }
    }
}
#else
template <bool inverse, bool unity>
inline void group4(C* a, C* b, C* c, C* d, Index m, C p, C q, C r) {
    for (Index j = 0; j < m; j++) {
        C u = a[j], v = b[j], s = c[j], t = d[j];
        if constexpr (inverse) {
            if constexpr (!unity) {
                v = multiply(v, std::conj(q));
                s = multiply(s, std::conj(p));
                t = multiply(t, std::conj(r));
            }
            auto a0 = u + v, a1 = u - v, a2 = s + t, a3 = rot(s - t);
            a[j] = a0 + a2;
            b[j] = a1 + a3;
            c[j] = a0 - a2;
            d[j] = a1 - a3;
        } else {
            auto a0 = u + s, a1 = v + t, a2 = u - s, a3 = rot(v - t);
            a[j] = a0 + a1;
            if constexpr (unity) {
                b[j] = a0 - a1;
                c[j] = a2 - a3;
                d[j] = a2 + a3;
            } else {
                b[j] = multiply(a0 - a1, q);
                c[j] = multiply(a2 - a3, p);
                d[j] = multiply(a2 + a3, r);
            }
        }
    }
}
#endif
template <bool inverse, Index Side = 0, bool center_stage = false, Index Width = Side>
void sweep(C* x, Index order, const Vec& roots) {
    const Index m = Side ? Side : order;
    const Index width = Width ? Width : m;
    // Fuse two radix-two stages at a time. DIF and DIT see the same
    // bit-reversed eta order, including the order inside a radix-four group.
    bool odd = (std::bit_width(m) - 1) & 1;
    auto two = [&]() {
        for (Index base = 0; base < m * width; base += 2 * width)
            for (Index i = 0; i < width; i++) {
                C a = x[base + i], b = x[base + width + i];
                x[base + i] = a + b;
                x[base + width + i] = a - b;
            }
    };
    if (!center_stage && odd && inverse)
        two();
    for (Index h = inverse ? (odd ? 2 : (center_stage ? 4 : 1)) : m / 4;
         h && h <= m / 4 && (!center_stage || h > 1); h = inverse ? 4 * h : h / 4) {
        Index step = m / (4 * h), pitch = h * width;
        for (Index group = 0; group < m; group += 4 * h)
            for (Index j = 0; j < h; j++) {
                C* a = x + (group + j) * width;
                if (!j)
                    group4<inverse, true>(a, a + pitch, a + 2 * pitch, a + 3 * pitch, width, {}, {},
                                          {});
                else
                    group4<inverse, false>(a, a + pitch, a + 2 * pitch, a + 3 * pitch, width,
                                           roots[j * step], roots[2 * j * step],
                                           roots[3 * j * step]);
            }
    }
    if (!center_stage && odd && !inverse)
        two();
}
// The bit-reversed frequencies of each group are a permutation of
// first + j*(M/rows), so their wrap points partition the output row.
// The last forward stage and the first inverse stage have no twiddles.
// Keep their group in a few scratch rows and read the translated slices
// directly. Splitting at the wrap positions leaves four linear streams.
template <Index M> void center(C* x, C* tmp, const Shape& rotations) {
    constexpr bool odd = (std::bit_width(M) - 1) & 1;
    constexpr Index rows = odd ? 2 : 4;
    for (Index start = 0; start < M; start += rows) {
        C* group = x + start * M;
        for (Index u = 0; u < M; u++) {
            auto a = group[u], b = group[u + M];
            if constexpr (odd) {
                tmp[u] = a + b;
                tmp[u + M] = a - b;
            } else {
                auto c = group[u + 2 * M], d = group[u + 3 * M];
                auto s = a + c, t = b + d, v = a - c, w = rot(b - d);
                tmp[u] = s + t;
                tmp[u + M] = s - t;
                tmp[u + 2 * M] = v - w;
                tmp[u + 3 * M] = v + w;
            }
        }
        const Index first = rotations[start], step = M / rows;
        for (Index i = 0; i <= rows; i++) {
            Index low = i ? first + (i - 1) * step : 0, high = i < rows ? first + i * step : M;
            if (low == high)
                continue;
            auto src = [&](Index r) {
                return tmp + r * M + ((low - rotations[start + r]) & (M - 1));
            };
            const C* a = src(0);
            const C* b = src(1);
            if constexpr (odd) {
                for (Index u = 0; u < high - low; u++) {
                    group[low + u] = a[u] + b[u];
                    group[low + u + M] = a[u] - b[u];
                }
            } else {
                const C* c = src(2);
                const C* d = src(3);
                for (Index u = 0; u < high - low; u++) {
                    auto s = a[u] + b[u], t = a[u] - b[u], v = c[u] + d[u], w = rot(c[u] - d[u]);
                    group[low + u] = s + v;
                    group[low + u + M] = t + w;
                    group[low + u + 2 * M] = s - v;
                    group[low + u + 3 * M] = t - w;
                }
            }
        }
    }
}
template <Index m> void finish(C* x, const Vec& diagonal_) {
    // The output rescaling by m cancels inverse normalization.
    // D(u,v)=D(v,u). Fuse both products with a single transpose and
    // share the twiddle across the two symmetric output positions.
    Index edge = std::min(m, Index(8));
    for (Index a = 0; a < m; a += edge)
        for (Index b = 0; b <= a; b += edge)
            for (Index j = a; j < a + edge; j++) {
                if (a == b)
                    x[j * m + j] = multiply(x[j * m + j], diagonal_[j * m + j]);
                for (Index k = b; k < b + edge && k < j; k++) {
                    auto u = x[j * m + k], v = x[k * m + j], w = diagonal_[j * m + k];
                    x[j * m + k] = multiply(v, w);
                    x[k * m + j] = multiply(u, w);
                }
            }
}
}
