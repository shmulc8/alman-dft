#include "kernel.hpp"
#include <map>
#include <array>
namespace alman::dyadic {
namespace {
Index reversed(Index x, Index n) {
    Index y = 0;
    for (; n > 1; n /= 2) {
        y = (y << 1) | (x & 1);
        x >>= 1;
    }
    return y;
}
}
Kernel::Kernel(const Shape& dims) : n_(volume(dims, Index(1) << 22)) {
    if (dims.size() == 2 && dims[0] == dims[1] && dims[0] >= 2) {
        side_ = dims[0];
        need(std::has_single_bit(side_), "dyadic square required");
        pairs_ = 1;
        for (Index j = 0; j < side_; j++) {
            rotations_.push_back(reversed(j, side_));
            roots_.push_back(root(j, side_));
        }
        diagonal_.resize(n_);
        for (Index j = 0; j < n_; j++)
            diagonal_[j] = roots_[((j / side_) * (j % side_)) % side_];
        return;
    }
    struct Pair {
        Index u, v, m;
    };
    std::vector<Pair> pairs;
    std::map<Index, Shape> byorder;
    Index pitch = 1;
    for (Index m : dims) {
        need(std::has_single_bit(m), "kernel requires dyadic factors");
        if (m > 1)
            byorder[m].push_back(pitch);
        pitch *= m;
    }
    auto stage = [&](Index stride, Index m, bool inverse) {
        for (Index h = 1; h < m; h *= 2) {
            Vec roots(h);
            for (Index j = 0; j < h; j++)
                roots[j] = root(j, 2 * h);
            forward_.push_back({stride, h, roots});
            if (inverse)
                back_.push_back({stride, h, std::move(roots)});
        }
    };
    first_.resize(n_);
    std::iota(first_.begin(), first_.end(), Index(0));

    for (auto& [m, s] : byorder) {
        for (Index i = 0; i + 1 < s.size(); i += 2) {
            pairs.push_back({s[i], s[i + 1], m});
            stage(s[i + 1], m, true);
        }
        if (s.size() % 2) {
            ++single_;
            Index b = s.back();
            stage(b, m, false);
            for (Index j = 0; j < n_; j++) {
                Index t = j / b % m;
                first_[j] = first_[j] - b * t + b * reversed(t, m);
            }
        }
    }
    pairs_ = pairs.size();
    if (!pairs_)
        return;
    last_.resize(n_);
    std::iota(last_.begin(), last_.end(), Index(0));
    shift_ = last_;
    diagonal_.assign(n_, 1.);
    for (auto [u, v, m] : pairs)
        for (Index j = 0; j < n_; j++) {
            Index a = j / u % m, b = j / v % m;
            diagonal_[j] *= root(a * b, m);
            first_[j] = first_[j] - v * b + v * reversed(b, m);
            // Inverse DFT is F J / m. Fold J into the shift and cancel
            // 1/m against the output diagonal's m before executing.
            shift_[j] =
                shift_[j] - u * a - v * b + u * ((a + b) % m) + v * reversed(b ? m - b : 0, m);
            last_[j] = last_[j] - u * a - v * b + u * b + v * a;
        }
}

void Kernel::butterflies(C* x, Index n, const std::vector<Stage>& stages) {
    for (auto& stage : stages) {
        Index d = stage.stride * stage.half;
        for (Index base = 0; base < n; base += 2 * d)
            for (Index j = 0; j < stage.half; j++) {
                Index start = base + j * stage.stride;
                for (Index k = start; k < start + stage.stride; k++) {
                    auto a = x[k], b = j ? x[k + d] * stage.roots[j] : x[k + d];
                    x[k] = a + b;
                    x[k + d] = a - b;
                }
            }
    }
}
void Kernel::execute(Vec& data, Stats& st, Vec& scratch, const C* input) const {
    need(!input || side_, "external input needs a square kernel");
    need(data.size() % n_ == 0, "incomplete dyadic tile");
    Index count = data.size() / n_;
    st.pairs += count * pairs_;
    st.unpaired += count * single_;
    st.base.butterflies += data.size() / 2 * (forward_.size() + back_.size());
    st.max_data_words = std::max(st.max_data_words, n_);
    if (side_) {
        st.calls += count;
        st.shared_changes += 2 * count;
        st.shifts += count;
        st.base.butterflies += data.size() * (std::bit_width(side_) - 1);
        if (!input)
            input = data.data();
        if (side_ >= 16 && scratch.size() < 4 * side_)
            scratch.resize(4 * side_);
        // Compile the sweep for each supported row length. The largest
        // plane has 2^22 entries, so only eleven widths are possible.
        auto run = [&]<Index M>() {
            for (Index offset = 0; offset < data.size(); offset += n_)
                square<M>(input + offset, data.data() + offset, scratch.data());
        };
        switch (side_) {
        case 2:
            run.template operator()<2>();
            break;
        case 4:
            run.template operator()<4>();
            break;
        case 8:
            run.template operator()<8>();
            break;
        case 16:
            run.template operator()<16>();
            break;
        case 32:
            run.template operator()<32>();
            break;
        case 64:
            run.template operator()<64>();
            break;
        case 128:
            run.template operator()<128>();
            break;
        case 256:
            run.template operator()<256>();
            break;
        case 512:
            run.template operator()<512>();
            break;
        case 1024:
            run.template operator()<1024>();
            break;
        case 2048:
            run.template operator()<2048>();
            break;
        default:
            throw std::logic_error("unhandled square order");
        }
        return;
    }
    if (scratch.size() < n_)
        scratch.resize(n_);
    if (pairs_) {
        st.calls += count;
        st.shared_changes += 2 * count;
        st.shifts += count;
    }
    for (Index t = 0; t < data.size(); t += n_) {
        C* x = data.data() + t;
        if (!pairs_) {
            for (Index j = 0; j < n_; j++)
                scratch[first_[j]] = x[j];
            butterflies(scratch.data(), n_, forward_);
            std::copy_n(scratch.data(), n_, x);
        } else {
            for (Index j = 0; j < n_; j++)
                scratch[first_[j]] = x[j] * diagonal_[j];
            butterflies(scratch.data(), n_, forward_);
            for (Index j = 0; j < n_; j++)
                x[shift_[j]] = scratch[j];
            butterflies(x, n_, back_);
            for (Index j = 0; j < n_; j++)
                scratch[last_[j]] = x[j] * diagonal_[j];
            std::copy_n(scratch.data(), n_, x);
        }
    }
}
} // namespace alman::dyadic

namespace alman::dyadic {
namespace {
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
template <bool inverse, Index Side = 0, bool center_stage = false>
void sweep(C* x, Index order, const Vec& roots) {
    const Index m = Side ? Side : order;
    // Fuse two radix-two stages at a time. DIF and DIT see the same
    // bit-reversed eta order, including the order inside a radix-four group.
    bool odd = (std::bit_width(m) - 1) & 1;
    auto two = [&]() {
        for (Index base = 0; base < m * m; base += 2 * m)
            for (Index i = 0; i < m; i++) {
                C a = x[base + i], b = x[base + m + i];
                x[base + i] = a + b;
                x[base + m + i] = a - b;
            }
    };
    if (!center_stage && odd && inverse)
        two();
    for (Index h = inverse ? (odd ? 2 : (center_stage ? 4 : 1)) : m / 4;
         h && h <= m / 4 && (!center_stage || h > 1); h = inverse ? 4 * h : h / 4) {
        Index step = m / (4 * h), pitch = h * m;
        for (Index group = 0; group < m; group += 4 * h)
            for (Index j = 0; j < h; j++) {
                C* a = x + (group + j) * m;
                if (!j)
                    group4<inverse, true>(a, a + pitch, a + 2 * pitch, a + 3 * pitch, m, {}, {},
                                          {});
                else
                    group4<inverse, false>(a, a + pitch, a + 2 * pitch, a + 3 * pitch, m,
                                           roots[j * step], roots[2 * j * step],
                                           roots[3 * j * step]);
            }
    }
    if (!center_stage && odd && !inverse)
        two();
}
}
void change_axis(Vec& data, Index m, bool inverse, walsh::Stats& stats) {
    need(m >= 2 && std::has_single_bit(m) && data.size() % (m * m) == 0, "bad square change");
    Vec roots(m);
    Shape flip(m);
    for (Index j = 0; j < m; j++) {
        roots[j] = root(j, m);
        flip[j] = reversed(j, m);
    }
    for (Index offset = 0; offset < data.size(); offset += m * m) {
        C* x = data.data() + offset;
        auto reorder = [&] {
            for (Index j = 0; j < m; j++)
                if (flip[j] > j)
                    std::swap_ranges(x + j * m, x + (j + 1) * m, x + flip[j] * m);
        };
        if (inverse) {
            reorder();
            sweep<true>(x, m, roots);
            for (Index t = 0; t < m * m; t++)
                x[t] *= 1. / double(m);
        } else {
            sweep<false>(x, m, roots);
            reorder();
        }
    }
    stats.butterflies += data.size() / 2 * (std::bit_width(m) - 1);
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
template <Index Side> void Kernel::square(const C* input, C* x, C* tmp) const {
    constexpr Index m = Side;
    for (Index i = 0; i < m * m; i++)
        x[i] = multiply(input[i], diagonal_[i]);
    if constexpr (Side >= 16) {
        sweep<false, Side, true>(x, m, roots_);
        center<Side>(x, tmp, rotations_);
        sweep<true, Side, true>(x, m, roots_);
    } else {
        sweep<false, Side>(x, m, roots_);
        for (Index j = 1; j < m; j++) {
            Index e = rotations_[j];
            C* row = x + j * m;
            std::array<C, Side> buf;
            for (Index k = 0; k < Side; k++)
                buf[k] = row[(k - e) & (Side - 1)];
            std::copy_n(buf.begin(), Side, row);
        }
        sweep<true, Side>(x, m, roots_);
    }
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
} // namespace alman::dyadic
