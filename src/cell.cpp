#include "alman/cell.hpp"
namespace alman::cell {
Pair::Pair(Index order, Transform transform, Stats& s)
    : m(order), n(checked_mul(m, m, Index(1) << 26)), fourier(std::move(transform)), stats(s) {
    need(order >= 2 && fourier, "invalid cell plan");
}
Index Pair::physical_size() const {
    return checked_mul(checked_mul(n, n), m, Index(1) << 21);
}
Vec Pair::embed(const Vec& x, bool triangular) const {
    Index copies = triangular ? 2 : 1, words = physical_size();
    need(x.size() == n * copies, "cell input size");
    Vec z(words * copies);
    for (Index h = 0; h < copies; h++)
        std::copy_n(x.begin() + n * h, n, z.begin() + words * h);
    stats.max_cell_words = std::max(stats.max_cell_words, z.size());
    return z;
}
Vec Pair::read(const Vec& z, bool triangular) const {
    Index copies = triangular ? 2 : 1, words = physical_size();
    need(z.size() == words * copies, "cell output size");
    Vec x(n * copies);
    for (Index h = 0; h < copies; h++)
        std::copy_n(z.begin() + words * h, n, x.begin() + n * h);
    return x;
}

Vec Pair::displacement(const Vec& state, Direction c, int exponent, bool triangular) const {
    const Index copies = triangular ? 2 : 1, w = physical_size();
    need(state.size() == w * copies, "displacement state size");
    Index pivot = 3;
    for (Index j = 0; j < 3; j++) {
        need(c[j] >= -1 && c[j] <= 1, "unit pivot required");
        if (c[j] && pivot == 3)
            pivot = j;
    }
    need(pivot < 3, "zero direction");
    ++stats.directions;
    stats.max_cell_words = std::max(stats.max_cell_words, state.size());
    Vec out(state.size()), freq(n * m * copies), a(m), b(m);
    Shape offset(m);
    auto change = [&](bool inverse) {
        Vec u = fourier(a);
        need(u.size() == m, "cell Fourier size");
        if (triangular) {
            Vec v = fourier(b);
            need(v.size() == m, "cell Fourier size");
            // Restrict B.2 to a length-two Jordan chain. The off-diagonal
            // derivative of (I-t(I-F^-1))^-1 at t=1 is F^2-F.
            for (Index f = 0; f < m; f++)
                v[f] += double(m) * a[f ? m - f : 0] - u[f];
            b = inverse ? row_inverse(v) : std::move(v);
            ++stats.triangular_rows;
        }
        a = inverse ? row_inverse(u) : std::move(u);
        stats.cell_rows += copies;
    };
    for (Index base = 0; base < n; base++) {
        std::array<std::int64_t, 3> z{};
        z[(pivot + 1) % 3] = base % m;
        z[(pivot + 2) % 3] = base / m;
        auto phase = c[0] * (z[1] - z[2]) + c[1] * (z[2] - z[0]) + c[2] * (z[0] - z[1]);
        Index dx = mod(exponent * phase, m);
        for (Index t = 0; t < m; t++) {
            Index label = 0;
            for (int j = 2; j >= 0; j--)
                label = m * label + mod(z[j] + c[j] * std::int64_t(t), m);
            offset[t] = n * label;
        }
        // A line through the auxiliary cells is invariant under both
        // the basis changes and the data translations. Its zero block
        // therefore needs no Fourier rows, even on a triangular batch.
        bool live = false;
        for (Index h = 0; h < copies && !live; h++)
            for (auto at : offset) {
                auto first = state.begin() + h * w + at;
                if (std::any_of(first, first + n, [](C v) { return v != C{}; })) {
                    live = true;
                    break;
                }
            }
        if (!live) {
            ++stats.zero_orbits;
            continue;
        }
        ++stats.live_orbits;
        for (Index j = 0; j < n; j++) {
            for (Index t = 0; t < m; t++) {
                a[t] = state[offset[t] + j];
                if (triangular)
                    b[t] = state[w + offset[t] + j];
            }
            change(false);
            for (Index f = 0; f < m; f++) {
                Index dest = f * n + (j % m + dx) % m + m * ((j / m + f) % m);
                freq[dest] = a[f];
                if (triangular)
                    freq[n * m + dest] = b[f];
            }
        }
        for (Index j = 0; j < n; j++) {
            for (Index f = 0; f < m; f++) {
                a[f] = freq[f * n + j];
                if (triangular)
                    b[f] = freq[n * m + f * n + j];
            }
            change(true);
            for (Index t = 0; t < m; t++) {
                out[offset[t] + j] = a[t];
                if (triangular)
                    out[w + offset[t] + j] = b[t];
            }
        }
    }
    return out;
}
Vec Pair::triple(const Vec& state, int p, bool tri) const {
    ++stats.physical_phases;
    auto t = displacement(state, {0, -1, 0}, p, tri);
    t = displacement(t, {-1, 1, 0}, p, tri);
    return displacement(t, {1, 0, 0}, p, tri);
}
Vec Pair::physical(const Vec& data, int p, bool tri) const {
    return read(triple(embed(data, tri), p, tri), tri);
}

Vec Pair::folded(const Vec& data, int p, bool tri) const {
    if (tri) {
        ++stats.folded_phases;
        return dual(data, p, Pulse::K);
    }
    need(data.size() == n, "folded data size");
    ++stats.folded_phases;
    Vec slice(m), freq(n), out(n);
    for (Index u = 0; u < m; u++) {
        for (Index v = 0; v < m; v++)
            slice[v] = data[u + m * v];
        auto y = fourier(slice);
        need(y.size() == m, "cell Fourier size");
        for (Index e = 0; e < m; e++)
            freq[(u + mod(std::int64_t(p) * std::int64_t(e), m)) % m + m * e] = y[e];
    }
    for (Index u = 0; u < m; u++) {
        for (Index e = 0; e < m; e++)
            slice[e] = freq[u + m * e];
        auto y = fourier(slice);
        need(y.size() == m, "cell Fourier size");
        for (Index v = 0; v < m; v++)
            out[u + m * v] = y[v ? m - v : 0] / double(m);
    }
    return out;
}

Vec Pair::project(const Vec& data, int p, bool erase, bool use_cells, bool tri) const {
    Index copies = tri ? 2 : 1;
    need(data.size() == copies * n, "project data size");
    if (erase)
        ++stats.e_branches;
    else
        ++stats.c_branches;
    if (tri && !use_cells)
        return dual(data, p, erase ? Pulse::Jump : Pulse::Cstep);
    Vec jump(n * copies);
    if (use_cells) {
        auto z = embed(data, tri);
        if (erase) {
            z = displacement(z, {0, 1, 0}, p, tri);
            z = displacement(z, {-1, 0, 0}, p, tri);
        } else
            z = displacement(z, {-1, 1, 0}, p, tri);
        // Boundary functional <0| on the digit and omega^(-z_0) on cells.
        auto words = z.size() / copies;
        for (Index label = 0; label < words / n; label++) {
            C a = root(-std::int64_t(label % m), m);
            for (Index h = 0; h < copies; h++)
                for (Index j = 0; j < n; j++)
                    jump[n * h + j] += a * z[h * words + n * label + j];
        }
    } else {
        for (Index v = 0; v < m; v++)
            std::copy_n(data.begin() + v * m, m, jump.begin() + ((v + 1) % m) * m);
        if (erase)
            jump = folded(jump, int(mod(-std::int64_t(p), m)));
    }
    // Input digit |0> + |1>. E = I - T_0^-1 T_1 after projection.
    for (Index j = 0; j < jump.size(); j++)
        jump[j] = erase ? data[j] - jump[j] : jump[j];
    return jump;
}
} // namespace alman::cell

namespace alman::cell {
// A triangular row is F + eps*(F^2-F), eps^2=0. A displacement is
// D + eps*((F_t-I)D + D(F_t-I)), with t the orbit coordinate. For a
// return to the zero cell an inserted F_t must keep t unchanged.
// For the digit boundary it yields a character sum instead.
Vec Pair::dual(const Vec& x, int exponent, Pulse op) const {
    need(x.size() == 2 * n, "two triangular copies required");
    Vec line(m), buf(x.size());
    auto basis = [&](const Vec& src, Vec& dst, bool inverse) {
        for (Index h = 0; h < 2; h++)
            for (Index u = 0; u < m; u++) {
                for (Index v = 0; v < m; v++)
                    line[v] = src[h * n + u + m * v];
                auto y = fourier(line);
                need(y.size() == m, "dual leaf shape");
                for (Index v = 0; v < m; v++)
                    dst[h * n + u + m * v] = inverse ? y[v ? m - v : 0] / double(m) : y[v];
            }
    };
    basis(x, buf, false);
    auto y = mixed_slice(m, buf, 0, exponent, op, true, stats);
    basis(y, buf, true);
    if (op == Pulse::Jump)
        for (Index j = 0; j < buf.size(); j++)
            buf[j] = x[j] - buf[j];
    return buf;
}
Vec mixed_slice(Index m, const Vec& x, Index first, int exponent, Pulse op, bool tri, Stats& st) {
    Index copies = tri ? 2 : 1, n = x.size() / copies;
    need(m >= 2 && m <= 8192 && n && n % m == 0 && n * copies == x.size() && first < m &&
             n / m <= m - first,
         "mixed plane bounds");
    if (tri)
        ++st.implicit_derivatives;
    Index p = mod(exponent, m), g = std::gcd(p, m), period = m / g;
    thread_local Vec roots;
    if (roots.size() != m) {
        roots.resize(m);
        for (Index j = 0; j < m; j++)
            roots[j] = root(j, m);
    }
    Vec out(x.size()), extra(tri ? m : 0);
    for (Index offset = 0; offset < n; offset += m) {
        Index e = first + offset / m;
        C scale = op == Pulse::K ? C(1) : roots[e];
        Index shift = op == Pulse::Cstep ? 0 : (e * p) % m;
        if (op == Pulse::Jump && shift)
            shift = m - shift;
        const C* a = x.data() + offset;
        for (Index u = 0; u < m; u++)
            out[offset + (u + shift) % m] = scale * a[u];
        if (!tri)
            continue;
        C q = roots[(e * e) % m];
        C spike = e == m - 1 ? double(m) * q : C{};
        C diag = op == Pulse::K ? 3. * (q - 1.) : spike - (op == Pulse::Jump ? 4. : 2.);
        if (op == Pulse::Jump) {
            // m[p*xi=0] and m[p*xi=eta] are rank-one sums in each
            // residue class modulo gcd(p,m). Evaluate them on u.
            for (Index r = 0; r < g; r++) {
                C zero = 0, matched = 0;
                for (Index k = 0; k < period; k++) {
                    C v = a[(r + p * k) % m];
                    zero += v;
                    matched += v * roots[(e * k) % m];
                }
                if (e % g)
                    matched = 0;
                for (Index k = 0; k < period; k++) {
                    C term = zero + q * std::conj(roots[(e * k) % m]) * matched;
                    extra[(r + p * k) % m] = double(g) * term;
                }
            }
        }
        for (Index u = 0; u < m; u++)
            out[n + offset + (u + shift) % m] = scale * (a[n + u] + diag * a[u] + extra[u]);
    }
    return out;
}
} // namespace alman::cell
