#include "alman/rows.hpp"
namespace alman::rows {
namespace {
Index wt(Index a) {
    return std::popcount(a);
}
struct Pass {
    Index g, labels, width, lo, hi, selected;
    Stats& st;
    Pass(Index count, Index n, Stats& stats) : g(count), width(n), st(stats) {
        if (g > 20)
            throw std::length_error("at most 20 subset bits");
        labels = Index(1) << g;
        st.peak_cube_words = checked_mul(labels, n, Index(1) << 22);
        double radius = std::sqrt(double(g));
        lo = st.retained_low == Stats::automatic ? Index(std::max(0., std::ceil(.5 * g - radius)))
                                                 : st.retained_low;
        hi = st.retained_high == Stats::automatic ? g - std::min(lo, g) : st.retained_high;
        need(lo <= hi && hi <= g && lo + hi == g, "complement-symmetric interval required");
        selected =
            st.chosen_subset == Stats::automatic ? (Index(1) << (g / 2)) - 1 : st.chosen_subset;
        need(selected < labels && retained(selected), "bad retained label");
        st.subset_count = labels;
        st.retained_count = 0;
        for (Index j = 0; j < labels; j++)
            st.retained_count += retained(j);
    }
    bool retained(Index a) const {
        return wt(a) >= lo && wt(a) <= hi;
    }
    Cube blank() const {
        return Cube(labels, Vec(width));
    }
    void project(Cube& x) {
        for (Index j = 0; j < labels; j++)
            if (!retained(j)) {
                ++st.projected_entries;
                for (auto& z : x[j]) {
                    st.discarded_l2 += std::norm(z);
                    z = 0.;
                }
            }
    }
    SumApply assemble(Apply f, SumApply sum) {
        need(f || sum, "row evaluator missing");
        return [this, f, sum](bool rising, Index limit, const Cube& x, Cube& y) {
            ++st.sum_calls;
            if (sum) {
                sum(rising, limit, x, y);
                return;
            }
            for (Index a = 0; a < labels; a++) {
                if (wt(a) > limit ||
                    std::all_of(x[a].begin(), x[a].end(), [](C z) { return z == C{}; }))
                    continue;
                for (Index i = 0; i < g; i++) {
                    Index bit = Index(1) << i, b = a ^ bit;
                    if (bool(a & bit) == rising || wt(b) > limit)
                        continue;
                    axpy(y[b], f(i, x[a]));
                    ++st.map_calls;
                }
            }
        };
    }

    // Backwards Horner recurrence for P exp(±U). The inner application
    // at k can only contribute from weight <= hi-k-1.
    Cube rise(const Cube& x, const SumApply& sum, double sign) {
        Cube y = blank();
        double inv = 1;
        for (Index k = 1; k <= hi; k++)
            inv /= double(k);
        for (Index k = hi + 1; k-- > 0;) {
            Cube v = blank();
            if (k < hi)
                sum(true, hi - k, y, v);
            for (Index j = 0; j < labels; j++)
                if (wt(j) <= hi - k) {
                    for (Index z = 0; z < width; z++)
                        v[j][z] = inv * x[j][z] + sign * v[j][z];
                }
            y.swap(v);
            inv *= double(k);
        }
        project(y);
        return y;
    }
    Cube lower(const Cube& x, const SumApply& sum) {
        Cube z = x, power = x;
        double inv = 1;
        for (Index k = 0; k < hi; k++) {
            Cube v = blank();
            sum(false, hi - k, power, v);
            inv /= double(k + 1);
            for (Index j = 0; j < labels; j++)
                if (wt(j) < hi - k)
                    axpy(z[j], v[j], inv);
            power.swap(v);
        }
        return z;
    }
    // Unlike the cheap passes, both operators in Delta act on the
    // unrestricted cube. H-1 powers suffice for H triangular copies.
    Cube correction(const Cube& x, const SumApply& exact, const SumApply& approx, bool rising,
                    double sign, Index height) {
        if (!approx || height == 1)
            return x;
        Cube out = x, power = x;
        double inv = 1;
        for (Index k = 1; k <= std::min(g, height - 1); k++) {
            Cube a = blank(), b = blank();
            exact(rising, g, power, a);
            approx(rising, g, power, b);
            ++st.delta_calls;
            inv *= sign / double(k);
            for (Index j = 0; j < labels; j++) {
                axpy(a[j], b[j], -1.);
                axpy(out[j], a[j], inv);
            }
            power.swap(a);
        }
        return out;
    }
    // With a single row the subset cube has only two entries. In each
    // pass the cheap map and Delta read the same source. Evaluate the
    // cheap map once and use it for both contributions, keeping their
    // original order of accumulation. All three passes remain live.
    Vec one_row(const Vec& x, const Apply& exact, const Apply& approx, Index height) {
        need(height > 0, "positive batch height required");
        st.batch_height = height;
        auto update = [&](Vec& dst, const Vec& src, double sign, bool correction_first) {
            if (std::all_of(src.begin(), src.end(), [](C v) { return v == C{}; }))
                return;
            auto cheap = approx ? approx(0, src) : exact(0, src);
            ++st.map_calls;
            ++st.sum_calls;
            if (!correction_first)
                axpy(dst, cheap, sign);
            if (approx && height > 1) {
                auto delta = exact(0, src);
                ++st.map_calls;
                ++st.sum_calls;
                ++st.delta_calls;
                axpy(delta, cheap, -1.);
                axpy(dst, delta, sign);
            }
            if (correction_first)
                axpy(dst, cheap, sign);
        };
        Vec low = x, high(width);
        update(high, low, -1., true);
        update(low, high, 1., false);
        for (auto& v : high)
            v = -v;
        update(high, low, 1., true);
        return high;
    }
    Vec run(const Vec& x, const SumApply& exact, const SumApply& approx, Index height) {
        need(height > 0, "positive batch height required");
        st.batch_height = height;
        auto& cheap = approx ? approx : exact;
        auto a = blank();
        a[selected] = x;
        a = correction(a, exact, approx, true, -1., height);
        a = rise(a, cheap, -1.);
        a = lower(a, cheap);
        a = correction(a, exact, approx, false, 1., height);
        for (Index j = 0; j < labels; j++)
            if (wt(j) & 1)
                for (auto& z : a[j])
                    z = -z;
        a = correction(a, exact, approx, true, 1., height);
        a = rise(a, cheap, 1.);
        // Reading the complemented label implements F in (5.1).
        return std::move(a[(labels - 1) ^ selected]);
    }
};
}
Vec product(Index g, const Vec& x, const Apply& f, Stats& s, const SumApply& sum) {
    Pass p(g, x.size(), s);
    if (g == 1 && !p.selected && f && !sum)
        return p.one_row(x, f, {}, 1);
    return p.run(x, p.assemble(f, sum), {}, 1);
}
Vec corrected(Index g, const Vec& x, const Apply& f, const Apply& a, Index h, Stats& s,
              const SumApply& fs, const SumApply& as) {
    Pass p(g, x.size(), s);
    if (g == 1 && !p.selected && f && a && !fs && !as)
        return p.one_row(x, f, a, h);
    return p.run(x, p.assemble(f, fs), p.assemble(a, as), h);
}
} // namespace alman::rows
