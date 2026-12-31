#include "joint.hpp"
#include "kernel.hpp"
#include "alman/cyclic.hpp"
#include <array>
#include <sstream>
namespace alman::cyclic {
constexpr Index max_order = Index(1) << 22;
Index length(Index r, bool central) {
    need(r >= 1 && r <= max_order, "supported orders are 1 through 4194304");
    if (r == 1)
        return 1;
    if (!central)
        return std::bit_floor(r / 2);
    Index m = 1;
    for (Index j = 1;; j++) {
        Index longer = m * (4 * j - 2) / j;
        if (longer > r / 2)
            break;
        m = longer;
    }
    return m;
}
Shape prime_powers(Index n) {
    need(n >= 1 && n <= max_order, "order outside factorization budget");
    Shape factors;
    for (Index p = 2; p <= n / p; p += (p == 2 ? 1 : 2))
        if (n % p == 0) {
            Index power = 1;
            do {
                n /= p;
                power *= p;
            } while (n % p == 0);
            factors.push_back(power);
        }
    if (n > 1)
        factors.push_back(n);
    return factors;
}
namespace {
using Op = std::function<Vec(const Vec&)>;
std::string shape(const Shape& dims) {
    std::string s;
    for (auto q : dims) {
        if (!s.empty())
            s += "x";
        s += std::to_string(q);
    }
    return s.empty() ? "1" : s;
}
struct Program {
    Op eval;
    std::string trace;
};
Program good(Index n, Index levels, const Config&, Stats&);
struct Axis {
    Index r, m, d, bins;
    Vec chirp;
    std::vector<Vec> spectra;
    Vec packed;
    Axis(Index order, Index child)
        : r(order), m(child), d((m + 1) / 2), bins((r + d - 1) / d), chirp(r) {
        for (Index t = 0; t < r; t++)
            chirp[t] = root(t * t, 2 * r);
    }
    void constants(const Op& ft, Stats& st) {
        // Always fill the full d by d circulant embedding. A short
        // final tile reads/writes only its valid prefix.
        for (std::int64_t i = 0; i < std::int64_t(bins); i++) {
            Vec kernel(m);
            for (std::int64_t delta = 1 - std::int64_t(d); delta < std::int64_t(d); delta++) {
                std::int64_t t = i * std::int64_t(d) + delta;
                kernel[mod(delta, m)] = root(-t * t, 2 * r);
            }
            spectra.emplace_back(ft(kernel));
            ++st.kernel_vectors;
            st.constants += m;
        }
    }
    // v_{-j}(t)=v_j(-t): opposite offsets reuse the reversed spectrum.
    C weight(Index a, Index b, Index f) const {
        return a >= b ? spectra[a - b][f] : spectra[b - a][f ? m - f : 0];
    }
    void pack(Index tile, Index pitch, Stats& st) {
        if (tile > 64)
            return;
        packed.resize((2 * bins - 1) * tile);
        st.constants += packed.size();
        for (Index i = 0; i < 2 * bins - 1; i++)
            for (Index f = 0; f < tile; f++)
                packed[i * tile + f] = weight(i, bins - 1, (f / pitch) % m);
    }
};
struct Tiled {
    Shape dims, child;
    Index N = 1, tile = 1, count = 1;
    Stats& st;
    std::vector<Axis> axes;
    Shape address, readout;
    Vec chirps;
    Program next;
    std::unique_ptr<dyadic::Kernel> kernel;
    Tiled(const Shape&, Index levels, const Config&, Stats&);
    Vec apply(const Vec&) const;
    void apply_line(const C* input, C* output, Index stride, Vec& data, Vec& scratch) const;
    std::pair<Vec, Vec> reversible(Vec x, Vec z) const;
    std::string trace() const {
        return shape(dims) + " -> tiles " + std::to_string(count) + " of " + shape(child) + " -> " +
               next.trace;
    }

  private:
    void elementary(C& x, C& z, C a) const;
    void add(Vec& source, Vec& target, double scale, bool reverse) const;
};
Tiled::Tiled(const Shape& orders, Index levels, const Config& cfg, Stats& stats)
    : dims(orders), st(stats) {
    N = volume(dims, max_order);
    need(!dims.empty() && (!levels || dims.size() == 1), "central lift expects one axis");
    for (auto r : dims) {
        Index m = length(r, levels != 0);
        child.push_back(m);
        axes.emplace_back(r, m);
        need(axes.back().bins <= 16, "too many tiles per axis");
        tile = checked_mul(tile, m, max_order);
        count = checked_mul(count, axes.back().bins, max_order * 4);
    }
    checked_mul(count, tile, max_order * 4);
    if (levels) {
        next = good(tile, levels - 1, cfg, st);
        axes[0].constants(next.eval, st);
    } else {
        if (cfg.dyadic.mode == dyadic::Mode::Stream && tile > 1)
            kernel = std::make_unique<dyadic::Kernel>(child);
        next.trace = "dyadic(" + shape(child) + ")";
        next.eval = [orders = child, config = cfg.dyadic, &stats](const Vec& x) {
            if (x.size() == 1)
                return x;
            return dyadic::tensor(x, orders, config, stats.dyadic);
        };
        for (auto& a : axes)
            a.constants(
                [&](const Vec& x) {
                    if (x.size() == 1)
                        return x;
                    return walsh::synchronized(x, {x.size()}, st.dyadic.base);
                },
                st);
    }

    if (dims.size() == 1) {
        chirps = std::move(axes.front().chirp);
        axes.front().pack(tile, 1, st);
        return;
    }
    chirps.assign(N, 1.);
    address.assign(N, 0);
    readout.assign(N, 0);
    Index pitch = 1, bin_pitch = 1, freq_pitch = 1;
    for (auto& a : axes) {
        a.pack(tile, freq_pitch, st);
        for (Index j = 0; j < N; j++) {
            Index t = j / pitch % a.r;
            chirps[j] *= a.chirp[t];
            Index u = t % a.d, base = tile * bin_pitch * (t / a.d);
            address[j] += base + freq_pitch * u;
            readout[j] += base + freq_pitch * (u ? a.m - u : 0);
        }
        bin_pitch *= a.bins;
        freq_pitch *= a.m;
        pitch *= a.r;
    }
}
// Operate on finite real/imaginary components so the inner loop can
// vectorize under strict arithmetic without reordering the sum.
inline C cmul(C a, C b) {
#if defined(__FP_FAST_FMA)
    return {std::fma(a.real(), b.real(), -a.imag() * b.imag()),
            std::fma(a.real(), b.imag(), a.imag() * b.real())};
#else
    return {a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real()};
#endif
}
void couple(Vec& data, Index tile, Index count, Index pitch, Index freq, const Axis& a,
            Vec& buffer) {
    // Reuse one buffer for all bands in the batch. Each weight is
    // contiguous in frequency and can be reused by many input tiles.
    if (!a.packed.empty() && data.size() <= 16384) {
        // Write directly into the next pass's input, even on a strided
        // axis. All output slots are assigned before the buffer swap.
        buffer.resize(data.size());
        for (Index group = 0; group < count; group += pitch * a.bins)
            for (Index t = 0; t < pitch; t++) {
                C* in = data.data() + (group + t) * tile;
                for (Index dst = 0; dst < a.bins; dst++) {
                    C* accum = buffer.data() + (group + t + dst * pitch) * tile;
                    for (Index src = 0; src < a.bins; src++) {
                        const C* w = a.packed.data() + (dst + a.bins - 1 - src) * tile;
                        const C* row = in + src * pitch * tile;
                        if (src == 0)
                            for (Index f = 0; f < tile; f++)
                                accum[f] = cmul(w[f], row[f]);
                        else
                            for (Index f = 0; f < tile; f++)
                                accum[f] += cmul(w[f], row[f]);
                    }
                }
            }
        data.swap(buffer);
        return;
    }
    std::array<C, 16> accum;
    for (Index group = 0; group < count; group += pitch * a.bins)
        for (Index t = 0; t < pitch; t++)
            for (Index f = 0; f < tile; f++) {
                Index start = (group + t) * tile + f, delta = tile * pitch, u = f / freq % a.m;
                for (Index dst = 0; dst < a.bins; dst++) {
                    C v = 0;
                    for (Index src = 0; src < a.bins; src++)
                        v += cmul(a.weight(dst, src, u), data[start + delta * src]);
                    accum[dst] = v;
                }
                for (Index dst = 0; dst < a.bins; dst++)
                    data[start + dst * delta] = accum[dst];
            }
}
Vec Tiled::apply(const Vec& x) const {
    need(x.size() == N, "tile input size");
    Vec data(count * tile), scratch, y(N);
    apply_line(x.data(), y.data(), 1, data, scratch);
    return y;
}
// One CRT line consumes its input completely before readout, so the
// strided source and destination may alias. Scratch is shared across
// successive lines of this axis, never across concurrent executions.
void Tiled::apply_line(const C* x, C* y, Index stride, Vec& data, Vec& scratch) const {
    ++st.reductions;
    st.max_spectral_words = std::max(st.max_spectral_words, count * tile);
    st.max_tile = std::max(st.max_tile, tile);
    std::fill(data.begin(), data.end(), C{});
    if (address.empty()) {
        auto d = axes.front().d;
        for (Index b = 0; b < count; b++)
            for (Index j = 0; j < std::min(d, N - b * d); j++)
                data[b * tile + j] = cmul(x[(b * d + j) * stride], chirps[b * d + j]);
    } else
        for (Index j = 0; j < N; j++)
            data[address[j]] = cmul(x[j * stride], chirps[j]);
    auto transform = [&]() {
        if (tile == 1)
            return;
        if (kernel) {
            kernel->execute(data, st.dyadic, scratch);
            return;
        }
        Vec line(tile);
        for (Index base = 0; base < data.size(); base += tile) {
            std::copy_n(data.begin() + base, tile, line.begin());
            line = next.eval(line);
            std::copy(line.begin(), line.end(), data.begin() + base);
        }
    };
    transform();
    st.tiles_in += count;
    // At a fixed frequency, the block coupling is a tensor product of
    // small Toeplitz matrices. Apply them successively.
    Index bin_pitch = 1, freq_pitch = 1;
    for (auto& a : axes) {
        couple(data, tile, count, bin_pitch, freq_pitch, a, scratch);
        st.products += count * tile * a.bins;
        freq_pitch *= a.m;
        bin_pitch *= a.bins;
    }
    transform();
    st.tiles_out += count;
    // Fuse negation of each frequency index and normalization with the
    // readout. Skip every padded output.
    double inv = 1. / double(tile);
    if (readout.empty()) {
        auto d = axes.front().d;
        for (Index b = 0; b < count; b++)
            for (Index j = 0; j < std::min(d, N - b * d); j++)
                y[(b * d + j) * stride] =
                    cmul(data[b * tile + (j ? tile - j : 0)] * inv, chirps[b * d + j]);
    } else
        for (Index j = 0; j < N; j++)
            y[j * stride] = cmul(data[readout[j]] * inv, chirps[j]);
}
Program good(Index n, Index levels, const Config& cfg, Stats& st) {
    if (n == 1)
        return {[](const Vec& v) { return v; }, "I1"};
    auto factors = prime_powers(n);
    // Sort by terminal size to bring pairs of equal dyadic orders together.
    std::stable_sort(factors.begin(), factors.end(),
                     [](Index a, Index b) { return length(a, false) < length(b, false); });
    Shape input(n), output(n);
    Index stride = 1;
    for (auto p : factors) {
        for (Index j = 0; j < n; j++) {
            input[j] = (input[j] + (j / stride % p) * (n / p)) % n;
            output[j] += (j % p) * stride;
        }
        stride *= p;
    }
    std::vector<std::shared_ptr<Tiled>> blocks;
    std::string description = "CRT(" + shape(factors) + ")[";
    for (Index b = 0; b < factors.size();) {
        Index e = b + 1;
        if (!levels)
            while (e < factors.size() && e - b < cfg.joint_axes &&
                   length(factors[b], false) == length(factors[e], false))
                ++e;
        Shape group(factors.begin() + b, factors.begin() + e);
        auto op = std::make_shared<Tiled>(group, levels, cfg, st);
        blocks.push_back(op);
        if (b)
            description += ", ";
        description += op->trace();
        b = e;
    }
    description += "]";
    return {[n, &st, in = std::move(input), out = std::move(output), blocks](const Vec& x) {
                need(x.size() == n, "CRT input size");
                Vec y(n), z(n);
                for (Index j = 0; j < n; j++)
                    y[j] = x[in[j]];
                Index pitch = 1;
                for (auto& op : blocks) {
                    Index r = op->N;
                    Vec data(op->count * op->tile), scratch;
                    for (Index b = 0; b < n; b += pitch * r)
                        for (Index t = 0; t < pitch; t++) {
                            auto* line = y.data() + b + t;
                            op->apply_line(line, line, pitch, data, scratch);
                        }
                    pitch *= r;
                }
                for (Index j = 0; j < n; j++)
                    z[j] = y[out[j]];
                st.good_permutations += 2;
                return z;
            },
            description};
}
void Tiled::elementary(C& x, C& z, C a) const {
    if (a == C{})
        return;
    auto shear = [&](C c) {
        C u = x, v = (-10. / 6.) * z / c;
        auto h = [&] {
            auto old = u;
            u += v;
            v = old - v;
        };
        h();
        v *= 2.;
        h();
        u *= 3.;
        h();
        x = u / 8.;
        z = v * (c / 10.);
        ++st.elementary_shears;
    };
    // A formally nonzero root sum can have tiny magnitude. Avoid dividing
    // by it in the scaled version of (6.3).
    if (std::abs(a) < .5) {
        shear(1.);
        shear(a - 1.);
        ++st.split_shears;
    } else
        shear(a);
}

void Tiled::add(Vec& src, Vec& dst, double scale, bool reverse) const {
    auto& a = axes.front();
    if (reverse)
        std::reverse(dst.begin() + 1, dst.end());
    for (Index j = 0; j < N; j++) {
        src[j] *= chirps[j];
        dst[j] *= std::conj(chirps[j]) / scale;
    }
    for (Index p = 0; p < a.bins; p++)
        for (Index q = 0; q < a.bins; q++) {
            Index na = std::min(a.d, N - p * a.d), nb = std::min(a.d, N - q * a.d);
            std::rotate(src.begin(), src.begin() + q * a.d, src.end());
            std::rotate(dst.begin(), dst.begin() + p * a.d, dst.end());

            // The suffix of the extension is left alone and never padded.
            for (Index flags = 0; flags < 4; flags++) {
                ++st.sign_projections;
                auto sign = [&]() {
                    if (flags & 1)
                        for (Index j = na; j < tile; j++)
                            dst[j] = -dst[j];
                    if (flags & 2)
                        for (Index j = nb; j < tile; j++)
                            src[j] = -src[j];
                };
                sign();
                Vec v = next.eval(Vec(src.begin(), src.begin() + tile));
                Vec w = next.eval(Vec(dst.begin(), dst.begin() + tile));
                for (Index j = 0; j < tile; j++)
                    elementary(v[j], w[j], a.weight(p, q, j) * .25);
                v = row_inverse(next.eval(v));
                w = row_inverse(next.eval(w));
                std::copy(v.begin(), v.end(), src.begin());
                std::copy(w.begin(), w.end(), dst.begin());
                st.restored_changes += 2;
                sign();
            }
            std::rotate(src.begin(), src.end() - q * a.d, src.end());
            std::rotate(dst.begin(), dst.end() - p * a.d, dst.end());
        }
    for (Index j = 0; j < N; j++) {
        src[j] *= std::conj(chirps[j]);
        dst[j] *= chirps[j] * scale;
    }
    if (reverse)
        std::reverse(dst.begin() + 1, dst.end());
}
std::pair<Vec, Vec> Tiled::reversible(Vec x, Vec z) const {
    need(axes.size() == 1 && x.size() == N && z.size() == N, "bad reversible inputs");
    add(z, x, 1., false);
    add(x, z, -1. / double(N), true);
    add(z, x, 1., false);
    std::reverse(z.begin() + 1, z.end());
    for (auto& v : z)
        v *= -double(N);
    return {std::move(z), std::move(x)};
}
}
struct Plan::Impl {
    Index n;
    Config cfg;
    Stats& stats;
    Program whole;
    std::shared_ptr<Tiled> outer;
    Impl(Index order, Config cfg, Stats& st) : n(order), cfg(cfg), stats(st) {
        need(n && n <= max_order, "order outside resource budget");
        need(cfg.central_levels <= 5 && cfg.joint_axes >= 1 && cfg.joint_axes <= 4,
             "invalid reduction policy");
        if (cfg.good_first)
            whole = good(n, cfg.central_levels, cfg, st);
        else {
            outer = std::make_shared<Tiled>(Shape{n}, cfg.central_levels, cfg, st);
            whole = {[op = outer](const Vec& x) { return op->apply(x); }, outer->trace()};
        }
    }
};
Plan::Plan(Index n, Config cfg, Stats& st) : p_(std::make_shared<Impl>(n, cfg, st)) {}
Vec Plan::operator()(const Vec& x) const {
    need(x.size() == p_->n, "cyclic shape");
    return p_->whole.eval(x);
}
std::pair<Vec, Vec> Plan::reversible(Vec x, Vec z) const {
    if (!p_->outer) {
        need(x.size() == p_->n && z.size() == p_->n, "bad copy size");
        Vec data = x;
        data.insert(data.end(), z.begin(), z.end());
        data.insert(data.end(), z.rbegin(), z.rend());
        data.insert(data.end(), x.rbegin(), x.rend());
        auto y = four_copies(data);
        Index n = p_->n;
        return {Vec(y.begin(), y.begin() + n), Vec(y.begin() + n, y.begin() + 2 * n)};
    }
    return p_->outer->reversible(std::move(x), std::move(z));
}
Vec Plan::four_copies(const Vec& data) const {
    Index n = p_->n;
    need(data.size() == 4 * n && p_->cfg.good_first && p_->cfg.central_levels == 0,
         "joint check requires four copies, --good-first and --levels 0");
    auto f = prime_powers(n);
    need(f.size() == 2 && *std::max_element(f.begin(), f.end()) <= 32,
         "joint check requires two prime powers, each at most 32");
    auto& st = p_->stats;
    auto make = [&](Index r) {
        Axis a(r, length(r, false));
        a.constants(
            [&](const Vec& q) { return walsh::synchronized(q, {q.size()}, st.dyadic.base); }, st);
        detail::AxisProgram op(r);
        auto weights = [&](Index i, Index j, Index k) { return a.weight(i, j, k); };
        op.addition(false, 1., false, a.chirp, a.m, a.bins, weights, st);
        op.addition(true, -1. / double(r), true, a.chirp, a.m, a.bins, weights, st);
        op.addition(false, 1., false, a.chirp, a.m, a.bins, weights, st);
        op.finish();
        return op;
    };
    Index a = f[0], b = f[1];
    Vec y(4 * n);
    for (Index copy = 0; copy < 4; copy++) {
        Index offset = (copy % 2) * a + (copy / 2) * 2 * n;
        for (Index j = 0; j < b; j++)
            for (Index i = 0; i < a; i++)
                y[offset + i + 2 * a * j] = data[copy * n + (i * b + j * a) % n];
    }
    auto left = make(a), right = make(b);
    y = detail::evaluate(left, right, std::move(y), p_->cfg.dyadic, st);
    Vec z(4 * n);
    for (Index copy = 0; copy < 4; copy++) {
        Index offset = (copy % 2) * a + (copy / 2) * 2 * n;
        for (Index i = 0; i < n; i++)
            z[copy * n + i] = y[offset + (i % a) + 2 * a * (i % b)];
    }
    st.good_permutations += 2;
    return z;
}
Index Plan::order() const {
    return p_->n;
}
std::string Plan::describe() const {
    return p_->whole.trace;
}
} // namespace alman::cyclic
