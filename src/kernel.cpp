#include "kernel.hpp"
#include "square_ops.hpp"
#include <map>
#include <array>
namespace alman::dyadic {
using square_ops::reversed;
using square_ops::sweep;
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
template <Index Side> void Kernel::square(const C* input, C* x, C* tmp) const {
    constexpr Index m = Side;
    for (Index i = 0; i < m * m; i++)
        x[i] = square_ops::multiply(input[i], diagonal_[i]);
    if constexpr (Side >= 16) {
        sweep<false, Side, true>(x, m, roots_);
        square_ops::center<Side>(x, tmp, rotations_);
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
    square_ops::finish<Side>(x, diagonal_);
}
} // namespace alman::dyadic
