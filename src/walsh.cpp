#include "alman/walsh.hpp"
#include "alman/short.hpp"
#include "alman/sort.hpp"
namespace alman::walsh {
namespace {
Index weight(Index x) {
    return std::popcount(x);
}
Index mirror(Index t, Index bits) {
    Index r = 0;
    while (bits--) {
        r = (r << 1) | (t & 1);
        t >>= 1;
    }
    return r;
}
Vec within(const Vec& x, Index bits, Stats& st, Config cfg) {
    Index n = x.size(), h = cfg.height;
    auto band = [&](Index mask) { return (weight(mask) + cfg.copy) / h; };
    if (!cfg.explicit_path) {
        // Contract the product of the V_j and cancel their parity signs.
        Vec a = x;
        for (Index i = 1; i < n; i *= 2)
            for (Index t = 0; t < n; t++)
                if (!(t & i) && band(t) == band(t | i))
                    a[t | i] += a[t];
        return a;
    }
    Index count = std::min(bits, h * h);
    Shape group(count);
    for (Index j = 0; j < bits; j++)
        group[j % count] |= Index(1) << j;
    std::vector<std::vector<sparse::Entry>> cache(Index(1) << count);
    auto product = [&](Index mask, const Vec& payload) {
        auto& entries = cache.at(mask);
        if (entries.empty()) {
            Index take = 0;
            for (Index j = 0; j < count; j++)
                if (mask & (Index(1) << j))
                    take |= group[j];
            for (Index col = 0; col < n; col++) {
                Index free = take & ~col;
                for (Index u = free;; u = (u - 1) & free) {
                    Index row = col | u;
                    if (band(col) == band(row))
                        entries.push_back({row, col, (weight(row & take) & 1) ? -1. : 1.});
                    if (!u)
                        break;
                }
            }
        }
        sparse::Stats counters;
        auto out = sparse::apply(n, entries, payload, counters, cfg.sparse);
        ++st.sparse_calls;
        st.cube_passes += counters.cube_passes;
        st.sparse_entries += entries.size();
        return out;
    };
    shorts::Stats counters;
    auto y = shorts::product(count, x, product, counters);
    st.explicit_shears += counters.shears;
    for (Index i = 0; i < n; i++)
        if (weight(i) & 1)
            y[i] = -y[i];
    return y;
}
}
Vec subset(const Vec& x, Stats& st, Config cfg) {
    need(std::has_single_bit(x.size()), "subset shape");
    if (x.size() == 1)
        return x;
    const Index bits = std::bit_width(x.size()) - 1;
    if (!cfg.height)
        cfg.height = std::max(Index(1), Index(std::sqrt(bits)));
    need(cfg.copy < cfg.height && cfg.height <= bits, "bad Walsh interval");
    need(!cfg.explicit_path || bits <= 8, "explicit interval supports at most eight bits");
    auto a = within(x, bits, st, cfg);
    Vec out(x.size());
    for (Index lo = 0; lo <= bits;) {
        Index cut = lo + cfg.height - (lo + cfg.copy) % cfg.height;
        Vec shell(x.size());
        for (Index j = 0; j < x.size(); j++)
            if (weight(j) >= lo && weight(j) < cut)
                shell[j] = a[j];
        ++st.intervals;
        if (cut <= bits) {
            sorting::Stats sub;
            shell = cfg.explicit_path ? sorting::low_via_sorting(bits, cut, shell, sub)
                                      : sorting::low(bits, cut, shell, sub);
            if (cfg.explicit_path)
                ++st.sorting_batches;
        }
        axpy(out, shell);
        lo = cut;
    }
    return out;
}
Vec hadamard(const Vec& x, Stats& st, Config cfg) {
    ++st.transforms;
    auto y = subset(Vec(x.rbegin(), x.rend()), st, cfg);
    std::reverse(y.begin(), y.end());
    for (Index i = 0; i < y.size(); i++) {
        double v = std::ldexp(1., int(weight(i)));
        y[i] *= (weight(i) & 1) ? -v : v;
    }
    return subset(y, st, cfg);
}

Vec synchronized(Vec x, const Shape& dims, Stats& st, Config cfg) {
    need(volume(dims) == x.size(), "synchronized size");
    Index stride = 1, largest = 1;
    for (Index m : dims) {
        need(std::has_single_bit(m), "synchronized dyadic order");
        largest = std::max(largest, m);
        Index bits = std::bit_width(m) - 1;
        for (Index t = 0; t < x.size(); t++) {
            Index j = t / stride % m, u = mirror(j, bits);
            if (u > j)
                std::swap(x[t], x[t + (u - j) * stride]);
        }
        stride *= m;
    }
    for (Index half = 1; half < largest; half *= 2) {
        ++st.sync_steps;
        Index mask = 0;
        stride = 1;
        for (Index m : dims) {
            if (m > half) {
                const Index bit = half * stride;
                mask |= bit;
                for (Index j = 0; j < half; j++) {
                    C twist = root(j, half * 2);
                    for (Index base = bit + j * stride; base < x.size(); base += bit * 2)
                        for (Index t = base; t < base + stride; t++)
                            x[t] *= twist;
                }
            }
            stride *= m;
        }
        Shape off;
        for (Index sub = mask;; sub = (sub - 1) & mask) {
            off.push_back(sub);
            if (sub == 0)
                break;
        }
        std::reverse(off.begin(), off.end());
        Vec cube(off.size());
        for (Index base = 0; base < x.size(); base++)
            if (!(base & mask)) {
                if (off.size() == 2 && !cfg.explicit_path) {
                    ++st.butterflies;
                    C a = x[base], b = x[base + mask];
                    x[base] = a + b;
                    x[base + mask] = a - b;
                } else {
                    for (Index t = 0; t < off.size(); t++)
                        cube[t] = x[base + off[t]];
                    Config c = cfg;
                    if (c.height > weight(mask))
                        c.height = weight(mask);
                    if (c.height)
                        c.copy %= c.height;
                    cube = hadamard(cube, st, c);
                    for (Index t = 0; t < off.size(); t++)
                        x[base + off[t]] = cube[t];
                    ++st.sync_cubes;
                }
            }
    }
    return x;
}
} // namespace alman::walsh
