#include "alman/nest.hpp"
#include "kernel.hpp"
#include "alman/dyadic.hpp"
#include <map>
namespace alman::dyadic {
namespace {
constexpr Index limit = Index(1) << 22;
bool zero(const Vec& x) {
    return std::all_of(x.begin(), x.end(), [](C v) { return v == C{}; });
}
Index reflect_index(Index x, Index modulus) {
    return x ? modulus - x : 0;
}
}
Pairs::Pairs(Shape orders, Config cfg, Stats& st) : m_(std::move(orders)), cfg_(cfg), st_(st) {
    const Index p = m_.size();
    need(p && p <= 10, "pair count must be in 1..10");
    for (Index m : m_) {
        need(std::has_single_bit(m) && m >= 2, "pair order is not dyadic");
        stride_.push_back(n_);
        n_ = checked_mul(n_, checked_mul(m, m, limit), limit);
    }
    st_.max_data_words = std::max(n_, st_.max_data_words);
    block_ = n_;
    if (cfg_.mode == Mode::Stream) {
        Shape dims;
        for (auto m : m_) {
            dims.push_back(m);
            dims.push_back(m);
        }
        kernel_ = std::make_shared<Kernel>(dims);
        return;
    }
    need(p <= 4, "expanded controls support at most four live pairs");
    if (cfg_.mode == Mode::Cells) {
        need(*std::max_element(m_.begin(), m_.end()) <= 8, "explicit cells limited to order 8");
    }
    if (cfg_.mode == Mode::Cells || cfg_.mode == Mode::Folded)
        copies_ = 2;
    g_ = cfg_.rows;
    if (!g_) {
        g_ = 1;
        while (g_ * std::bit_width(2 * g_ - 1) * std::bit_width(2 * g_ - 1) < p)
            ++g_;
    }
    need(g_ >= 1 && g_ <= p, "row count exceeds number of pairs");
    slots_ = (p + g_ - 1) / g_;
    schedule_ = shorts::compile(slots_);
    signs_ = Index(1) << p;
    block_ = checked_mul(signs_, checked_mul(copies_, n_, limit), limit);
    for (Index j = 0; j < g_; j++)
        controls_ = checked_mul(controls_, schedule_.labels, limit);
    if (!striped())
        checked_mul(batch_words(), Index(1) << g_, limit);

    if (cfg_.explicit_leaf) {
        // Compile the recurring one-bit stage from §4 basis inputs.
        // Store only this fixed two-by-two primitive.
        for (auto e : {Vec{1., 0.}, Vec{0., 1.}}) {
            auto y = walsh::hadamard(e, st_.base, {1, 0, true, sparse::Strategy::Cube});
            h1_.insert(h1_.end(), y.begin(), y.end());
        }
        // F.1 applies the tiny matrix through a shared work index.
        // Two distinct basis inputs also check both independent labels.
        nest::Stats nest;
        h1_ = alman::nest::apply(2, {{h1_[0], h1_[2], h1_[1], h1_[3]}}, {1., 0., 0., 1.}, nest);
        st_.work_swaps += nest.swaps;
        ++st_.compiled_leaves;
    }
}
Index Pairs::batch_words() const {
    return checked_mul(block_, controls_, limit);
}
Vec Pairs::leaf(const Vec& x) const {
    Index m = x.size();
    if (m == 2) {
        ++st_.base.butterflies;
        if (h1_.empty())
            return {x[0] + x[1], x[0] - x[1]};
        return {h1_[0] * x[0] + h1_[2] * x[1], h1_[1] * x[0] + h1_[3] * x[1]};
    }
    if (!h1_.empty()) {
        Vec y(x);
        for (Index j = 1, k = 0; j < m; j++) {
            Index bit = m / 2;
            while (k & bit) {
                k ^= bit;
                bit >>= 1;
            }
            k |= bit;
            if (j < k)
                std::swap(y[j], y[k]);
        }
        for (Index h = 1; h < m; h *= 2)
            for (Index j = 0; j < h; j++) {
                C twiddle = root(j, 2 * h);
                for (Index a = j; a < m; a += 2 * h) {
                    C u = y[a], v = y[a + h] * twiddle;
                    y[a] = h1_[0] * u + h1_[2] * v;
                    y[a + h] = h1_[1] * u + h1_[3] * v;
                    ++st_.base.butterflies;
                }
            }
        return y;
    }
    return walsh::synchronized(x, {m}, st_.base);
}

Vec Pairs::change(Vec x, bool invert) const {
    ++st_.shared_changes;
    if (m_.size() == 1) {
        change_axis(x, m_.front(), invert, st_.base);
        return x;
    }
    Index count = volume(m_);
    Shape u(count), v(count), rev(count);
    for (Index a = 0; a < count; a++) {
        Index digits = a;
        for (Index j = 0; j < m_.size(); j++) {
            Index m = m_[j], d = digits % m;
            digits /= m;
            u[a] += d * stride_[j];
            v[a] += d * stride_[j] * m;
            rev[a] += reflect_index(d, m) * stride_[j] * m;
        }
    }
    Vec line(count);
    for (Index base = 0; base < x.size(); base += n_)
        for (Index offset : u) {
            for (Index a = 0; a < count; a++)
                line[a] = x[base + offset + v[a]];
            if (zero(line))
                continue;
            line = walsh::synchronized(std::move(line), m_, st_.base);
            for (Index a = 0; a < count; a++)
                x[base + offset + (invert ? rev[a] : v[a])] =
                    invert ? line[a] / double(count) : line[a];
        }
    return x;
}
Vec Pairs::translate(const Vec& x, Index mask, Index sign) const {
    ++st_.shifts;
    Vec y(x.size());
    for (Index a = 0; a < x.size(); a++) {
        Index to = a;
        for (Index bits = mask; bits; bits &= bits - 1) {
            Index i = std::countr_zero(bits), m = m_[i], b = stride_[i];
            Index u = a / b % m, e = a / (b * m) % m;
            Index t = (u + (((sign >> i) & 1) ? reflect_index(e, m) : e)) % m;
            to = to - u * b + t * b;
        }
        y[to] = x[a];
    }
    return y;
}
Vec Pairs::w(const Vec& x, Index mask, bool tri) const {
    if (!mask)
        return x;
    Vec y(x.size());
    Index words = n_ * copies_;
    for (Index sign = 0; sign < signs_; sign++) {
        Vec a(x.begin() + sign * words, x.begin() + (sign + 1) * words);
        if (zero(a))
            continue;
        if (cfg_.mode == Mode::Shared)
            a = translate(a, mask, sign);
        else {
            phase::Column p(m_.size());
            for (Index j = 0; j < m_.size(); j++)
                if ((mask >> j) & 1)
                    p[j] = ((sign >> j) & 1) ? -1 : 1;
            phase::Config cfg{cfg_.mode == Mode::Cells,  cfg_.expand_gamma, 1,        tri,
                              cfg_.mode == Mode::Folded, first_eta_,        eta_rows_};
            phase::Network net(m_, [this](const Vec& v) { return leaf(v); }, cfg, st_.g);
            if (tri || copies_ == 1)
                a = net.powers(a, p);
            else {
                for (Index h = 0; h < copies_; h++) {
                    Vec plane(a.begin() + h * n_, a.begin() + (h + 1) * n_);
                    if (zero(plane))
                        continue;
                    plane = net.powers(plane, p);
                    std::copy(plane.begin(), plane.end(), a.begin() + h * n_);
                }
            }
        }
        std::copy(a.begin(), a.end(), y.begin() + (sign ^ mask) * words);
    }
    return y;
}
Vec Pairs::row(const Vec& x, Index r, const shorts::Step& step, bool tri) const {
    ++st_.row_calls;
    Index pitch = 1;
    for (Index i = 0; i < r; i++)
        pitch *= schedule_.labels;
    Vec out = x;
    for (Index c = 0; c < controls_; c++) {
        Index digit = c / pitch % schedule_.labels;
        bool negated = false;
        for (auto& term : step.terms)
            if (digit == term.source) {
                Index to = c - digit * pitch + term.target * pitch;
                if (!negated) {
                    for (Index k = c * block_; k < (c + 1) * block_; k++)
                        out[k] = -x[k];
                    negated = true;
                }
                Index mask = 0;
                for (Index j = 0; j < slots_; j++)
                    if (((term.factors >> j) & 1) && j * g_ + r < m_.size())
                        mask |= Index(1) << (j * g_ + r);
                Vec src(x.begin() + c * block_, x.begin() + (c + 1) * block_);
                if (zero(src))
                    continue;
                auto add = w(src, mask, tri);
                for (Index j = 0; j < block_; j++)
                    out[to * block_ + j] += term.weight * add[j];
            }
    }
    return out;
}

Vec Pairs::layers(Vec x) const {
    for (auto& step : schedule_.steps) {
        if (step.kind == shorts::Step::Kind::signed_permutation) {
            // Tensor product of the (identical) row control instructions.
            Vec out(x.size());
            for (Index c = 0; c < controls_; c++) {
                Index dest = 0, pitch = 1;
                double coefficient = 1;
                for (Index i = 0; i < g_; i++) {
                    auto digit = c / pitch % schedule_.labels;
                    auto it = std::find_if(step.terms.begin(), step.terms.end(),
                                           [&](auto& t) { return t.source == digit; });
                    need(it != step.terms.end(), "incomplete signed permutation");
                    dest += it->target * pitch;
                    pitch *= schedule_.labels;
                    coefficient *= it->weight;
                }
                for (Index j = 0; j < block_; j++)
                    out[dest * block_ + j] = coefficient * x[c * block_ + j];
            }
            x.swap(out);
            continue;
        }
        ++st_.whitehead_shears;
        auto exact = [&](Index i, const Vec& v) { return row(v, i, step, false); };
        auto approx = [&](Index i, const Vec& v) { return row(v, i, step, true); };
        rows::Stats counters;
        if (copies_ == 2) {
            x = rows::corrected(g_, x, exact, approx, cfg_.correct ? 2 : 1, counters);
            if (cfg_.correct)
                ++st_.corrected_passes;
        } else
            x = rows::product(g_, x, exact, counters);
        st_.sum_calls += counters.sum_calls;
        st_.delta_calls += counters.delta_calls;
        // R_i=Z_i(I+M_i). Undo the signs on sources.
        for (Index c = 0; c < controls_; c++) {
            bool neg = false;
            for (Index i = 0, v = c; i < g_; i++, v /= schedule_.labels) {
                auto label = v % schedule_.labels;
                if (std::any_of(step.terms.begin(), step.terms.end(),
                                [&](auto& a) { return a.source == label; }))
                    neg = !neg;
            }
            if (neg)
                for (Index j = 0; j < block_; j++)
                    x[c * block_ + j] *= -1.;
        }
    }
    return x;
}
Vec Pairs::diagonals(Vec x, bool finish) const {
    Vec out(x.size());
    for (Index a = 0; a < n_; a++) {
        Index transposed = 0;
        C d = 1.;
        for (Index i = 0; i < m_.size(); i++) {
            Index m = m_[i], t = a / stride_[i], u = t % m, v = t / m % m;
            d *= root(u * v, m);
            if (finish)
                d *= double(m);
            transposed += (v + m * u) * stride_[i];
        }
        for (Index base = 0; base < x.size(); base += n_)
            out[base + (finish ? transposed : a)] = x[base + a] * d;
    }
    return out;
}
Vec Pairs::reflect(Vec x, bool finish) const {
    Vec out(x.size());
    for (Index c = 0; c < controls_; c++)
        for (Index s = 0; s < signs_; s++) {
            Index dest = finish ? (signs_ - 1) ^ s : s;
            for (Index a = 0; a < n_; a++) {
                Index b = a;
                for (Index bits = dest; bits; bits &= bits - 1) {
                    Index i = std::countr_zero(bits), m = m_[i], stride = stride_[i] * m;
                    Index v = a / stride % m;
                    b = b - v * stride + reflect_index(v, m) * stride;
                }
                for (Index j = 0; j < copies_; j++)
                    out[c * block_ + (dest * copies_ + j) * n_ + b] =
                        x[c * block_ + (s * copies_ + j) * n_ + a];
            }
        }
    return out;
}

Vec Pairs::batch(Vec x) const {
    need(x.size() == batch_words(), "incorrect dyadic batch");
    checked_mul(x.size(), Index(1) << g_, limit);
    if (cfg_.mode == Mode::Stream) {
        kernel_->execute(x, st_);
        return x;
    }
    st_.max_control_words = std::max(st_.max_control_words, batch_words());
    ++st_.calls;
    st_.pairs += m_.size();
    x = diagonals(std::move(x), false);

    bool mixed = cfg_.mode == Mode::Shared || cfg_.mode == Mode::Folded;
    x = reflect(std::move(x), false);
    if (mixed)
        x = change(std::move(x), false);
    x = layers(std::move(x));
    if (mixed)
        x = change(std::move(x), true);
    x = reflect(std::move(x), true);
    return diagonals(std::move(x), true);
}
bool Pairs::striped() const {
    return cfg_.mode == Mode::Folded && m_.size() == 1 && cfg_.stripe_words &&
           n_ > cfg_.stripe_words;
}
Vec Pairs::stripes(const Vec& x) const {
    // All phases, erasures and correction terms preserve eta. Reflect
    // only outside this region. With sign zero as input, D0 is identity
    // and the final X selects sign one for readout.
    ++st_.calls;
    ++st_.pairs;
    Vec data = x;
    data.insert(data.end(), x.rbegin(), x.rend());
    data = change(diagonals(std::move(data), false), false);
    Index m = m_.front(), height = std::max(Index(1), cfg_.stripe_words / m);
    Vec second(n_);
    Pairs view = *this;
    for (Index e = 0; e < m; e += height) {
        view.first_eta_ = e;
        view.eta_rows_ = std::min(height, m - e);
        Index words = view.n_ = m * view.eta_rows_;
        view.block_ = 4 * words;
        auto count = view.batch_words();
        checked_mul(count, 2, limit);
        st_.max_control_words = std::max(st_.max_control_words, count);
        Vec temp(count);
        std::copy_n(data.begin() + e * m, words, temp.begin());
        std::copy_n(data.begin() + n_ + e * m, words, temp.begin() + words);
        temp = view.layers(std::move(temp));
        std::copy_n(temp.begin() + 3 * words, words, second.begin() + e * m);
    }
    return diagonals(change(std::move(second), true), true);
}
void Pairs::apply_into(const Vec& x, Vec& out) const {
    need(x.size() == n_, "bad paired input size");
    if (cfg_.mode == Mode::Stream && m_.size() == 1) {
        out.resize(n_);
        Vec scratch;
        kernel_->execute(out, st_, scratch, x.data());
    } else
        out = apply(x);
}
Vec Pairs::apply(const Vec& x) const {
    need(x.size() == n_, "bad paired input size");
    if (cfg_.mode == Mode::Stream)
        return batch(x);
    Vec y;
    if (striped())
        y = stripes(x);
    else {
        Vec dirty(batch_words());
        std::copy(x.begin(), x.end(), dirty.begin());
        if (copies_ == 2)
            std::reverse_copy(x.begin(), x.end(), dirty.begin() + n_);
        y = batch(std::move(dirty));
    }
    // Read the last copy to exercise the correction on genuine leakage.
    if (copies_ == 2) {
        auto b = y.data() + (striped() ? 0 : n_);
        // The second input was reversed in spatial order. Undoing it
        // requires the corresponding Fourier-domain phase and reflection.
        Vec out(n_);
        for (Index a = 0; a < n_; a++) {
            Index j = 0;
            C phase = 1.;
            for (Index i = 0; i < m_.size(); i++) {
                Index m = m_[i], u = a / stride_[i] % m, v = a / stride_[i] / m % m;
                j += (reflect_index(u, m) + m * reflect_index(v, m)) * stride_[i];
                phase *= root(-std::int64_t(u + v), m);
            }
            out[a] = phase * b[j];
        }
        return out;
    }
    y.resize(n_);
    return y;
}
Vec tensor(Vec x, const Shape& dims, Config cfg, Stats& st) {
    need(x.size() == volume(dims, limit), "bad dyadic tensor size");
    if (cfg.mode == Mode::Stream) {
        Kernel(dims).execute(x, st);
        return x;
    }
    Shape stride(dims.size());
    std::map<Index, Shape> byorder;
    Index b = 1;
    for (Index j = 0; j < dims.size(); j++) {
        Index m = dims[j];
        need(std::has_single_bit(m), "non-dyadic tensor");
        if (m > 1)
            byorder[m].push_back(j);
        stride[j] = b;
        b *= m;
    }
    Shape axes, orders, single;
    for (auto& [m, ids] : byorder) {
        if (ids.size() % 2) {
            single.push_back(ids.back());
            ids.pop_back();
        }
        axes.insert(axes.end(), ids.begin(), ids.end());
        for (Index j = 0; j < ids.size() / 2; j++)
            orders.push_back(m);
    }
    auto offsets = [&](const Shape& selected) {
        Shape map{0};
        for (auto i : selected) {
            Index count = map.size();
            for (Index a = 1; a < dims[i]; a++)
                for (Index j = 0; j < count; j++)
                    map.push_back(map[j] + a * stride[i]);
        }
        return map;
    };
    auto paired = offsets(axes), rest = offsets(single);
    if (!orders.empty()) {
        Pairs plan(orders, cfg, st);
        Vec data(paired.size());
        for (Index base : rest) {
            for (Index j = 0; j < paired.size(); j++)
                data[j] = x[base + paired[j]];
            data = plan.apply(data);
            for (Index j = 0; j < paired.size(); j++)
                x[base + paired[j]] = data[j];
        }
    }
    if (!single.empty()) {
        st.unpaired += single.size();
        Shape shape;
        for (auto i : single)
            shape.push_back(dims[i]);
        Vec line(rest.size());
        for (Index base : paired) {
            for (Index j = 0; j < rest.size(); j++)
                line[j] = x[base + rest[j]];
            line = walsh::synchronized(std::move(line), shape, st.base);
            for (Index j = 0; j < rest.size(); j++)
                x[base + rest[j]] = line[j];
        }
    }
    return x;
}
} // namespace alman::dyadic
