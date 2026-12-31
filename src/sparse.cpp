#include "alman/sparse.hpp"
#include <map>
namespace alman::sparse {
namespace {
struct Layer {
    Shape perm, inverse;
    Vec weight;
};
// Complete the bipartite multigraph to t-regular, using zero-weight
// parallel edges when necessary. Peel one exact matching at a time.
std::vector<Layer> decompose(Index n, const std::vector<Entry>& entries, Stats& st) {
    Shape rows(n), cols(n);
    std::vector<std::vector<Vec>> graph(n, std::vector<Vec>(n));
    for (auto& e : entries) {
        graph[e.col][e.row].push_back(e.value);
        ++rows[e.row];
        ++cols[e.col];
    }
    Index degree = st.degree = std::max(*std::max_element(rows.begin(), rows.end()),
                                        *std::max_element(cols.begin(), cols.end()));
    need(degree <= 8, "explicit cube supports degree up to eight");
    for (Index j = 0, r = 0; j < n; j++)
        while (cols[j] < degree) {
            while (r < n && rows[r] == degree)
                ++r;
            need(r < n, "regularization failed");
            graph[j][r].push_back(0.);
            ++cols[j];
            ++rows[r];
        }
    std::vector<Layer> layers;
    for (Index k = 0; k < degree; k++) {
        Shape match(n, n), seen(n, n);
        for (Index input = 0; input < n; input++) {
            auto augment = [&](auto&& self, Index j) -> bool {
                for (Index r = 0; r < n; r++)
                    if (!graph[j][r].empty() && seen[r] != input) {
                        seen[r] = input;
                        if (match[r] == n || self(self, match[r])) {
                            match[r] = j;
                            return true;
                        }
                    }
                return false;
            };
            need(augment(augment, input), "matching failed");
        }
        Layer layer{Shape(n), match, Vec(n)};
        for (Index r = 0; r < n; r++) {
            Index j = match[r];
            layer.perm[j] = r;
            layer.weight[j] = graph[j][r].back();
            graph[j][r].pop_back();
        }
        layers.push_back(std::move(layer));
    }
    return layers;
}
// One isolated grid word in (6.1). All slots outside the selected
// address cancel. Write j+1 into a blank d-bit address, then erase it
// with the telescoping lookup of D.1. Translation covariance gives
// every column from the zero input column.
Vec neighbors(Index t, Stats& st) {
    const Index d = 2 * std::bit_width(t), width = Index(1) << (2 * d);
    Vec q(width);
    q[0] = 1.;
    auto subset = [&](Vec& v, double step) {
        for (Index b = 1; b < width; b *= 2)
            for (Index j = 0; j < width; j++)
                if (j & b)
                    v[j] += step * v[j ^ b];
    };
    subset(q, -1.);
    st.grid_words = width;
    auto lookup = [&](Index a) { return a && a <= t ? Index(1) << (a - 1) : 0; };
    Vec flip(Index(1) << t);
    for (Index j = 1; j <= t; j++) {
        Index word = 0, address = 0, data = 0;
        for (Index i = 0; i < d; i++) {
            Index bit = (j >> i) & 1;
            word |= (bit ? 2 : 1) << (2 * i);
            if (bit)
                address ^= Index(1) << i;
        }
        for (Index i = 0; i < d; i++)
            if ((j >> i) & 1) {
                Index prev = address;
                address ^= Index(1) << i;
                data ^= lookup(prev) ^ lookup(address);
            }
        need(address == 0, "dirty address");
        Vec marked(width);
        marked[word] = q[word];
        subset(marked, 1.);
        flip[data] += marked.back();
        ++st.grid_moves;
    }
    return flip;
}

// Sites on different factors commute in (C.1). Evaluate the surviving
// single-site commutator over the full (symbol, j, w) register.
Vec cube(Index n, const std::vector<Entry>& entries, const Vec& x, Stats& st) {
    need(n <= 32, "explicit cube supports dimension up to 32");
    auto layers = decompose(n, entries, st);
    Index t = layers.size();
    if (t == 0)
        return Vec(n);
    auto flip = neighbors(t, st);
    Index star = std::bit_ceil(t + 1), nw = Index(1) << t, total = 2 * star * n * nw;
    auto id = [&](Index s, Index j, Index w) { return (s * n + j) * nw + w; };
    auto permute = [&](const Vec& v, bool inverse) {
        Vec y(total);
        for (Index s = 0; s < 2 * star; s++)
            for (Index j = 0; j < n; j++) {
                Index r = s == 0 ? star : s == star ? 0 : s, k = j;
                if (s > 0 && s <= t)
                    k = inverse ? layers[s - 1].inverse[j] : layers[s - 1].perm[j];
                std::copy_n(v.begin() + id(s, j, 0), nw, y.begin() + id(r, k, 0));
            }
        return y;
    };
    auto adjacency = [&](const Vec& v) {
        Vec y(total);
        for (Index p = 1; p <= t; p++) {
            Index bit = Index(1) << (p - 1);
            for (Index s = 0; s < 2 * star; s++)
                for (Index j = 0; j < n; j++)
                    for (Index w = 0; w < nw; w++)
                        y[id(s ^ p, j, w ^ bit)] += flip[bit] * v[id(s, j, w)];
            st.visited += total;
        }
        ++st.cube_passes;
        return y;
    };
    auto R = [&](const Vec& v) { return permute(adjacency(permute(v, false)), true); };
    auto W = [&](const Vec& v) {
        Vec y(total);
        for (Index p = 1; p <= t; p++)
            for (Index j = 0; j < n; j++)
                for (Index w = 0; w < nw; w++)
                    y[id(p, j, w)] = layers[p - 1].weight[j] * v[id(p, j, w)];
        return y;
    };
    Vec v(total);
    for (Index j = 0; j < n; j++)
        v[id(0, j, 0)] = x[j];
    auto commutator = [&](const Vec& u) {
        Vec a = W(adjacency(u));
        axpy(a, adjacency(W(u)), -1.);
        return a;
    };
    Vec result = R(commutator(v));
    axpy(result, commutator(R(v)), -1.);
    Vec y(n);
    for (Index j = 0; j < n; j++)
        y[j] = result[id(star, j, 0)];
    return y;
}
}
Vec apply(Index n, const std::vector<Entry>& entries, const Vec& x, Stats& st, Strategy method) {
    need(x.size() == n && n > 0, "sparse shape");
    st = {};
    std::map<std::pair<Index, Index>, C> merged;
    for (auto& e : entries) {
        need(e.row < n && e.col < n, "sparse coordinate");
        merged[{e.row, e.col}] += e.value;
    }
    std::vector<Entry> live;
    for (auto& [key, v] : merged)
        if (v != C{})
            live.push_back({key.first, key.second, v});
    st.entries = live.size();
    if (method == Strategy::Cube)
        return cube(n, live, x, st);
    Vec out(n);
    for (auto& e : live)
        out[e.row] += e.value * x[e.col];
    st.visited = live.size();
    return out;
}
} // namespace alman::sparse
