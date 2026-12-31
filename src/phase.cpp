#include "alman/phase.hpp"
#include <map>
#include <tuple>
namespace alman::phase {
namespace {
bool empty(const Vec& v) {
    return std::all_of(v.begin(), v.end(), [](C x) { return x == C{}; });
}
using Maps = std::vector<Transform>;
struct Polynomial {
    std::vector<majority::Term> main, err;
    Polynomial(Index t, Index e) {
        main = majority::polynomial(t, t + 2 * e);
        auto expanded = majority::expand_one_minus_z(t, t + 2 * e, e);
        need(expanded.constant.value() == 1 && expanded.low_support_terms.empty(),
             "bad erasure support");
        err = std::move(expanded.terms);
    }
};
const Polynomial& polynomial(Index t, Index e) {
    thread_local std::map<std::pair<Index, Index>, Polynomial> plans;
    return plans.try_emplace(std::make_pair(t, e), t, e).first->second;
}
// Fold the one-column, one-erasure walk in the (u,eta) basis. Its
// diagonal is K_p. Its lower entry D_p satisfies, with r=-2p,
//   D_p = a K_p + B I + C K_r + U Q_0(p) + T Q_eta(p) - v^3 D_r/2.
// Here Q_j(p) has multiplier m[p*xi=j]. This follows by expanding
// E^3-3E^2 = -2I+3J-J^3 with J=v K_{-p}, then collecting the lower
// coefficients of K, C and J in cell::mixed_slice. On Q_eta, K_r acts
// as q^-2. The spike in C' and J' cancels. The recursion stops at D_0=0.
Vec one_column(const Vec& x, Index m, Index first, Index p, bool triangular, Index depth,
               Stats& stats) {
    const Index n = x.size() / (triangular ? 2 : 1), mask = m - 1;
    const Index levels = std::countr_zero(m) - std::countr_zero(p);
    ++stats.cell.folded_phases;
    if (triangular) {
        stats.fused_levels += levels;
        stats.levels += levels;
        stats.max_depth = std::max(stats.max_depth, depth + levels);
        stats.max_live_columns = std::max(stats.max_live_columns, Index(1));
        stats.cell.implicit_derivatives += levels;
    }
    thread_local Vec roots;
    if (roots.size() != m) {
        roots.resize(m);
        for (Index j = 0; j < m; j++)
            roots[j] = root(j, m);
    }
    Vec out(x.size());
    for (Index base = 0; base < n; base += m) {
        const Index eta = first + base / m, shift = p * eta & mask;
        const C* src = x.data() + base;
        C* upper = out.data() + base;
        std::copy_n(src, m - shift, upper + shift);
        std::copy_n(src + m - shift, shift, upper);
        if (!triangular)
            continue;
        C* dst = upper + n;
        const C v = roots[eta], v3 = roots[3 * eta & mask], q = roots[eta * eta & mask];
        const C a = 3. * (q - 1.), b = 1.5 * v * (2. - a), c = .5 * v3 * (a - 6.);
        const C dc = 1.5 * (v3 - v), match = 1.5 * (v3 * std::conj(q) - v * q);
        for (Index u = 0; u < m; u++)
            dst[(u + shift) & mask] = src[n + u] + a * src[u];
        C weight = 1.;
        for (Index power = p; power; power = (-2 * power) & mask) {
            const Index next = (-2 * power) & mask, offset = (next * eta) & mask;
            // Combine the child's a*K_r with the parent's C*K_r.
            const C left = weight * b, right = weight * (next ? -3. * v3 : c);
            for (Index u = 0; u < m; u++)
                dst[u] += left * src[u] + right * src[(u - offset) & mask];
            const Index g = power & -power;
            const C zero_weight = double(g) * weight * dc, eta_weight = double(g) * weight * match;
            for (Index r = 0; r < g; r++) {
                C zero{}, cross{};
                if ((eta & (g - 1)) || match == C{}) {
                    for (Index u = r; u < m; u += g)
                        zero += src[u];
                    zero *= zero_weight;
                    for (Index u = r; u < m; u += g)
                        dst[u] += zero;
                } else {
                    Index u = r;
                    for (Index k = 0; k < m / g; k++, u = (u + power) & mask) {
                        zero += src[u];
                        cross += src[u] * roots[(eta * k) & mask];
                    }
                    zero *= zero_weight;
                    cross *= eta_weight;
                    for (Index k = 0; k < m / g; k++, u = (u + power) & mask)
                        dst[u] += zero + cross * std::conj(roots[(eta * k) & mask]);
                }
            }
            weight *= -.5 * v3;
        }
    }
    return out;
}

}
Vec match(const Vec& in, const std::vector<Edge>& w, const Maps& l, const Maps& r, Stats& s,
          bool expanded) {
    need(!l.empty() && !r.empty(), "empty matching family");
    for (auto& a : w)
        need(a.left < l.size() && a.right < r.size() && a.map, "bad matching edge");
    if (!expanded) {
        Vec dst(in.size());
        std::map<std::pair<Index, Index>, Vec> buckets;
        for (auto& a : w) {
            auto& group =
                buckets.try_emplace(std::make_pair(a.left, a.right), in.size()).first->second;
            axpy(group, a.map(in));
        }
        for (auto& [key, x] : buckets) {
            axpy(dst, r[key.second](l[key.first](x)));
            ++s.matched_products;
        }
        return dst;
    }
    need(l.size() + r.size() <= 12, "explicit gamma guard");
    const Index labels = Index(1) << (l.size() + r.size());
    need(!in.empty() && in.size() % labels == 0, "gamma layout");
    const Index n = in.size() / labels;
    auto apply = [&](int which, const Vec& x) {
        Vec out(x.size());
        for (Index mask = 0; mask < labels; mask++) {
            Vec block(x.begin() + mask * n, x.begin() + (mask + 1) * n);
            if (empty(block))
                continue;
            auto edge = [&](Index left, Index right, const Transform& fn) {
                Index dest = mask;
                int sign = 1;
                // Z prefixes run separately within each commuting family.
                if (left < l.size()) {
                    Index bit = Index(1) << left;
                    if (std::popcount(mask & (bit - 1)) & 1)
                        sign = -sign;
                    dest ^= bit;
                }
                if (right < r.size()) {
                    Index bit = Index(1) << right;
                    if (std::popcount((mask >> l.size()) & (bit - 1)) & 1)
                        sign = -sign;
                    dest ^= bit << l.size();
                }
                auto part = fn(block);
                need(part.size() == n, "gamma map shape");
                for (Index j = 0; j < n; j++)
                    out[dest * n + j] += double(sign) * part[j];
                ++s.gamma_edges;
            };
            if (which == 0)
                for (auto& a : w)
                    edge(a.left, a.right, a.map);
            if (which == 1)
                for (Index i = 0; i < l.size(); i++)
                    edge(i, r.size(), l[i]);
            if (which == 2)
                for (Index i = 0; i < r.size(); i++)
                    edge(l.size(), i, r[i]);
        }
        return out;
    };
    auto inner = [&](const Vec& x) {
        Vec out = apply(0, apply(1, x));
        axpy(out, apply(1, apply(0, x)));
        for (auto& z : out)
            z *= .5;
        return out;
    };
    Vec out = inner(apply(2, in));
    axpy(out, apply(2, inner(in)));
    for (auto& z : out)
        z *= .5;
    return out;
}

Network::Network(Shape m, Transform f, Config c, Stats& s)
    : orders(std::move(m)), fourier(std::move(f)), cfg(c), stats(s) {
    need(!(c.mixed && c.physical), "physical cells expect spatial data");
    need(!orders.empty() && fourier && cfg.erasures <= 2, "bad phase plan");
    for (auto v : orders)
        need(std::has_single_bit(v) && v >= 2 && v <= 8192, "dyadic pair required");
    volume(orders, 8192);
}
Vec Network::factor(const Vec& x, Index axis, int exponent, char kind) const {
    const auto m = orders[axis];
    cell::Pair pair(m, fourier, stats.cell);
    auto mixed = [&](const Vec& v) {
        cell::Pulse op;
        if (kind == 'K') {
            op = cell::Pulse::K;
            ++stats.cell.folded_phases;
        } else if (kind == 'E') {
            op = cell::Pulse::Jump;
            ++stats.cell.e_branches;
        } else {
            op = cell::Pulse::Cstep;
            ++stats.cell.c_branches;
        }
        return cell::mixed_slice(m, v, cfg.first_eta, exponent, op, cfg.triangular, stats.cell);
    };
    if (cfg.mixed && orders.size() == 1)
        return mixed(x);
    Index stride = 1;
    for (Index i = 0; i < axis; i++)
        stride *= orders[i] * orders[i];
    Index copies = cfg.triangular ? 2 : 1, slab = x.size() / copies;
    Vec out(x.size()), line(m * m * copies);
    for (Index base = 0; base < slab; base += m * m * stride)
        for (Index t = 0; t < stride; t++) {
            for (Index h = 0; h < copies; h++)
                for (Index j = 0; j < m * m; j++)
                    line[h * m * m + j] = x[h * slab + base + t + j * stride];
            Vec y;
            if (cfg.mixed)
                y = mixed(line);
            else if (kind == 'K')
                y = cfg.physical ? pair.physical(line, exponent, cfg.triangular)
                                 : pair.folded(line, exponent, cfg.triangular);
            else {
                y = pair.project(line, exponent, kind == 'E', cfg.physical, cfg.triangular);
                // A multi-coordinate column shares one digit, so first form
                // the product of jumps. Subtract from identity only once.
                if (kind == 'E')
                    for (Index j = 0; j < y.size(); j++)
                        y[j] = line[j] - y[j];
            }
            for (Index h = 0; h < copies; h++)
                for (Index j = 0; j < m * m; j++)
                    out[h * slab + base + t + j * stride] = y[h * m * m + j];
        }
    return out;
}
Vec Network::slot(const Vec& x, const Column& col, char kind) const {
    Vec y = x;
    for (Index i = 0; i < col.size(); i++)
        if (col[i])
            y = factor(y, i, col[i], kind);
    if (kind == 'E')
        for (Index j = 0; j < y.size(); j++)
            y[j] = x[j] - y[j];
    return y;
}
Vec Network::powers(const Vec& data, const Column& p) const {
    need(p.size() == orders.size(), "bad phase powers");
    Columns c;
    for (Index j = 0; j < p.size(); j++)
        if (p[j]) {
            c.emplace_back(orders.size(), 0);
            c.back()[j] = p[j];
        }
    return apply(data, c);
}
Vec Network::apply(const Vec& data, const Columns& columns) const {
    Index v = volume(orders);
    if (cfg.eta_rows) {
        need(cfg.mixed && orders.size() == 1 && cfg.first_eta < v &&
                 cfg.eta_rows <= v - cfg.first_eta,
             "stripe bounds");
    } else
        need(!cfg.first_eta, "unexpected eta offset");
    need(data.size() == v * (cfg.eta_rows ? cfg.eta_rows : v) * (cfg.triangular ? 2 : 1),
         "bad phase shape");
    Columns c;
    for (auto col : columns) {
        need(col.size() == orders.size(), "bad column width");
        bool active = false;
        for (Index j = 0; j < orders.size(); j++) {
            col[j] = int(mod(col[j], orders[j]));
            active |= col[j] != 0;
        }
        if (active)
            c.push_back(std::move(col));
    }
    need(c.size() <= 4 && orders.size() <= 4, "at most four live phase columns or pairs");
    return run(data, c, 0);
}

Vec Network::run(const Vec& x, const Columns& cols, Index depth) const {
    if (cols.empty())
        return x;
    need(depth < 16, "phase order failed to decrease");

    if (cfg.mixed && orders.size() == 1 && cols.size() == 1 && cfg.erasures == 1 &&
        !cfg.expand_gamma)
        return one_column(x, orders[0], cfg.first_eta, cols[0][0], cfg.triangular, depth, stats);
    ++stats.levels;
    stats.max_depth = std::max(stats.max_depth, depth + 1);
    stats.max_live_columns = std::max(stats.max_live_columns, cols.size());
    // Every trailing all-padding column has C=I and E=0. In the walk,
    // each consumes exactly one row, leaving t+2e rows for t live columns.
    const Index q =
        cfg.erasures ? cfg.erasures * (Index(1) << 20) : std::max(Index(4), orders.size());
    stats.folded_slots += q - cols.size();
    if (cols.size() == 1 && cfg.erasures == 1 && !cfg.expand_gamma) {
        // The projected three-row walk has two distinct C monomials
        // and two E monomials. Reuse prefixes in both. The x^3 term
        // goes through its matching recursive list, raised to -2.
        const auto& col = cols[0];
        Vec c = slot(x, col, 'C');
        Vec cube = slot(slot(c, col, 'C'), col, 'C');
        Columns sub;
        for (Index j = 0; j < orders.size(); j++) {
            if (Index p = mod(-2LL * col[j], orders[j]); p) {
                sub.emplace_back(orders.size(), 0);
                sub.back()[j] = int(p);
            }
        }
        stats.live_children += sub.size();
        stats.lists += 1 + !sub.empty();
        stats.matched_products += 1 + !sub.empty();
        cube = run(cube, sub, depth + 1);
        Vec square = slot(slot(x, col, 'E'), col, 'E');
        Vec error = slot(square, col, 'E');
        axpy(error, square, -3.);
        error = slot(error, col, 'K');
        for (Index j = 0; j < c.size(); j++)
            c[j] = .5 * (3. * c[j] - cube[j] - error[j]);
        stats.main_terms += 2;
        stats.erasure_terms += 2;
        return c;
    }
    auto& poly = polynomial(cols.size(), cfg.erasures);
    std::map<Columns, Index> distinct;
    Maps left, right{[](const Vec& in) { return in; }};
    std::vector<Edge> w;
    for (auto& term : poly.main) {
        // Each live coordinate can occupy a separate child of its parent.
        // Combine repetitions of the same multiplier modulo its order.
        Shape count(cols.size());
        for (auto v : term.variables)
            ++count[v.column];
        Columns children;
        for (Index j = 0; j < orders.size(); j++) {
            std::int64_t exponent = 0;
            for (Index t = 0; t < cols.size(); t++) {
                need(count[t] % 2 == 1, "even majority multiplicity");
                exponent -= std::int64_t(count[t] - 1) * cols[t][j];
            }
            if (auto p = mod(exponent, orders[j]); p) {
                children.emplace_back(orders.size(), 0);
                children.back()[j] = int(p);
            }
        }
        stats.live_children += children.size();
        // The entire pruned tree fits before the 2q cut at these widths.
        // The right list is the (unique) identity in this workload.
        auto [it, inserted] = distinct.emplace(children, left.size());
        if (inserted) {
            ++stats.lists;
            left.push_back([&, children](const Vec& in) { return run(in, children, depth + 1); });
        }
        w.push_back({it->second, 0, [&, term](const Vec& in) {
                         ++stats.main_terms;
                         Vec y = in;
                         for (auto v : term.variables)
                             y = slot(y, cols[v.column], 'C');
                         for (auto& a : y)
                             a *= term.coefficient.value();
                         return y;
                     }});
    }
    Vec out;
    if (cfg.expand_gamma) {
        need(left.size() + right.size() <= 12, "gamma expansion too large");
        Vec dirty(checked_mul(x.size(), Index(1) << (left.size() + right.size()), 1 << 21));
        std::copy(x.begin(), x.end(), dirty.begin());
        out = match(dirty, w, left, right, stats, true);
        out.resize(x.size());
    } else
        out = match(x, w, left, right, stats, false);
    // J_i^T J_j vanishes off the diagonal. Stream the surviving terms,
    // then use linearity to apply the common K once.
    Vec error(x.size());
    for (auto& term : poly.err) {
        ++stats.erasure_terms;
        auto y = x;
        for (auto v : term.variables)
            y = slot(y, cols[v.column], 'E');
        axpy(error, y, term.coefficient.value());
    }
    for (auto& col : cols)
        error = slot(error, col, 'K');
    axpy(out, error, -1.);
    return out;
}
} // namespace alman::phase
