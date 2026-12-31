#include "joint.hpp"
#include <map>
namespace alman::cyclic::detail {
namespace {
Shape identity(Index n) {
    Shape p(n);
    std::iota(p.begin(), p.end(), Index(0));
    return p;
}
Round idle(Index n) {
    Round out;
    for (Index i = 0; i < n; i++)
        out.push_back({{i}, {i}, {1.}, {1.}});
    return out;
}
}
void AxisProgram::append(Round a) {
    Shape used(2 * r), written(2 * r);
    for (auto& s : a) {
        Index q = s.from.size();
        need(q && s.to.size() == q && s.pre.size() == q && s.post.size() == q,
             "incomplete weighted slice");
        for (auto i : s.from)
            need(i < 2 * r && !used[i]++, "input slice collision");
        for (auto i : s.to)
            need(i < 2 * r && !written[i]++, "output slice collision");
    }
    for (Index i = 0; i < 2 * r; i++) {
        need(used[i] == written[i], "inconsistent active space");
        if (!used[i])
            a.push_back({{i}, {i}, {1.}, {1.}});
    }
    rounds.push_back(std::move(a));
}
void AxisProgram::weighted(const Shape& from, const Vec& pre) {
    Round z;
    for (Index i = 0; i < 2 * r; i++)
        z.push_back({{from[i]}, {i}, {pre[i]}, {1.}});
    append(std::move(z));
}
void AxisProgram::addition(bool first_source, double scale, bool reverse, const Vec& chirp, Index m,
                           Index bins, const std::function<C(Index, Index, Index)>& weight,
                           Stats& st) {
    const Index sx = first_source ? 0 : r, sz = r - sx, d = (m + 1) / 2;
    auto map = identity(2 * r);
    Vec factor(2 * r);
    for (Index j = 0; j < r; j++) {
        map[sz + j] = sz + (reverse && j ? r - j : j);
        factor[sx + j] = chirp[j];
        factor[sz + j] = std::conj(chirp[j]) / scale;
    }
    weighted(map, factor);
    for (Index a = 0; a < bins; a++)
        for (Index b = 0; b < bins; b++)
            for (Index s = 0; s < 4; s++) {
                ++st.sign_projections;
                Shape src(m), dst(m);
                Vec signx(m, 1.), signz(m, 1.);
                for (Index j = 0; j < m; j++) {
                    src[j] = sx + (b * d + j) % r;
                    dst[j] = sz + (a * d + j) % r;
                    if ((s & 2) && (j >= d || b * d + j >= r))
                        signx[j] = -1.;
                    if ((s & 1) && (j >= d || a * d + j >= r))
                        signz[j] = -1.;
                }
                append({{src, src, signx, Vec(m, 1.)}, {dst, dst, signz, Vec(m, 1.)}});
                // Equation (6.3). Split tiny coefficients into two safe shears.
                for (Index pass = 0; pass < 2; pass++) {
                    Round h[3];
                    for (Index j = 0; j < m; j++) {
                        C c = .25 * weight(a, b, j);
                        if (c == C{})
                            continue;
                        if (std::abs(c) < .5) {
                            if (pass == 0)
                                ++st.split_shears;
                            c = pass == 0 ? C(1.) : c - 1.;
                        } else if (pass)
                            continue;
                        ++st.elementary_shears;
                        Shape pair{src[j], dst[j]};
                        h[0].push_back({pair, pair, {1., (-10. / 6.) / c}, {1., 2.}});
                        h[1].push_back({pair, pair, {1., 1.}, {3., 1.}});
                        h[2].push_back({pair, pair, {1., 1.}, {.125, c / 10.}});
                    }
                    if (!h[0].empty())
                        for (auto& round : h)
                            append(std::move(round));
                }

                auto inverse = [&](const Shape& idx, const Vec& signs) {
                    Shape to = idx;
                    std::reverse(to.begin() + 1, to.end());
                    Vec out(m);
                    for (Index j = 0; j < m; j++)
                        out[j] = signs[j ? m - j : 0] / double(m);
                    return Slice{idx, std::move(to), Vec(m, 1.), std::move(out)};
                };
                append({inverse(src, signx), inverse(dst, signz)});
                st.restored_changes += 2;
            }
    for (Index j = 0; j < r; j++) {
        factor[sx + j] = std::conj(chirp[j]);
        factor[map[sz + j]] = scale * chirp[j];
    }
    weighted(map, factor);
}
void AxisProgram::finish() {
    Shape m(2 * r);
    Vec factor(2 * r, 1.);
    for (Index i = 0; i < r; i++) {
        m[i] = r + (i ? r - i : 0);
        factor[i] = -double(r);
        m[r + i] = i;
    }
    weighted(m, factor);
}
Vec evaluate(const AxisProgram& a, const AxisProgram& b, Vec x, dyadic::Config cfg, Stats& st) {
    const Index stride = 2 * a.r;
    need(x.size() == stride * 2 * b.r, "joint size");
    Round ia = idle(2 * a.r), ib = idle(2 * b.r);
    std::map<Index, std::unique_ptr<dyadic::Pairs>> kernels;
    Vec out(x.size());
    for (Index k = 0; k < std::max(a.rounds.size(), b.rounds.size()); k++) {
        const auto& ar = k < a.rounds.size() ? a.rounds[k] : ia;
        const auto& br = k < b.rounds.size() ? b.rounds[k] : ib;
        for (auto& t : br)
            for (auto& s : ar) {
                Index m = s.from.size(), n = t.from.size();
                if (m * n == 1) {
                    out[s.to[0] + stride * t.to[0]] = x[s.from[0] + stride * t.from[0]] * s.pre[0] *
                                                      t.pre[0] * s.post[0] * t.post[0];
                    continue;
                }
                Vec v(m * n);
                for (Index j = 0; j < n; j++)
                    for (Index i = 0; i < m; i++)
                        v[i + m * j] = x[s.from[i] + stride * t.from[j]] * s.pre[i] * t.pre[j];
                if (m == n) {
                    auto& q = kernels[m];
                    if (!q)
                        q = std::make_unique<dyadic::Pairs>(Shape{m}, cfg, st.dyadic);
                    v = q->apply(v);
                } else {
                    st.dyadic.unpaired += (m > 1) + (n > 1);
                    v = walsh::synchronized(std::move(v), {m, n}, st.dyadic.base);
                }
                for (Index j = 0; j < n; j++)
                    for (Index i = 0; i < m; i++)
                        out[s.to[i] + stride * t.to[j]] = v[i + m * j] * s.post[i] * t.post[j];
            }
        x.swap(out);
    }
    return x;
}
} // namespace alman::cyclic::detail
