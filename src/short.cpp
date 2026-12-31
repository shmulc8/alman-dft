#include "alman/short.hpp"

#include <algorithm>
#include <bit>
#include <limits>
#include <stdexcept>

namespace alman::shorts {
namespace {

constexpr std::size_t word_bits = std::numeric_limits<std::uint64_t>::digits;

void add_permutation(Schedule& out, std::size_t labels, std::size_t mask, const std::string& name) {
    Step step{Step::Kind::signed_permutation, {}, name};
    step.terms.reserve(labels);
    for (std::size_t c = 0; c < labels; ++c) {
        // N(W) contains -I on control zero and +I on control one.
        const bool one = (c & (std::size_t{1} << mask)) != 0;
        step.terms.push_back({c, c, one ? 1.0 : -1.0, 0});
    }
    out.steps.push_back(std::move(step));
}

void add_shear(Schedule& out, std::size_t labels, std::size_t bit) {
    Step step{Step::Kind::shear, {}, "rise control bit " + std::to_string(bit)};
    const std::size_t stride = std::size_t{1} << bit;
    const std::size_t period = stride << 1;
    const std::uint64_t factors = std::uint64_t{1} << bit;
    step.terms.reserve(labels / 2);
    for (std::size_t base = 0; base < labels; base += period)
        for (std::size_t off = 0; off < stride; ++off)
            step.terms.push_back({base + off, base + off + stride, 1.0, factors});
    out.steps.push_back(std::move(step));
}

void add_single_shear(Schedule& out, std::uint64_t factors) {
    Step step{Step::Kind::shear, {{0, 1, 1.0, factors}}, "single-bit transfer"};
    out.steps.push_back(std::move(step));
}

void add_complement(Schedule& out, std::size_t labels) {
    Step step{Step::Kind::signed_permutation, {}, "restore control labels"};
    step.terms.reserve(labels);
    const std::size_t all = labels - 1;
    for (std::size_t c = 0; c < labels; ++c)
        step.terms.push_back({c, all ^ c, 1.0, 0});
    out.steps.push_back(std::move(step));
}

} // namespace

Schedule compile(std::size_t k) {
    if (k >= word_bits)
        throw std::invalid_argument("short product needs fewer than 64 controls");
    Schedule out;
    out.controls = k;
    if (k == 0) {
        return out;
    }
    if (k > 12) {
        // Both labels undergo the same product. A nonzero second input
        // never mixes into the first output after the third repetition.
        out.labels = 2;
        out.explicit_graph = false;
        for (std::size_t bit = 0; bit < k; ++bit)
            for (int repetition = 0; repetition < 3; ++repetition) {
                add_permutation(out, 2, 0, "single-bit N control");
                add_single_shear(out, std::uint64_t{1} << bit);
                add_complement(out, 2);
            }
        return out;
    }
    out.labels = std::size_t{1} << k;
    out.explicit_graph = true;
    // (F N(V_0) ... N(V_{k-1}))^3 = I_control tensor product(V_i).
    for (int repetition = 0; repetition < 3; ++repetition) {
        for (std::size_t i = 0; i < k; ++i) {
            add_permutation(out, out.labels, i, "signed N control " + std::to_string(i));
            add_shear(out, out.labels, i);
        }
        add_complement(out, out.labels);
    }
    return out;
}

Vec product(std::size_t k, const Vec& x, const Apply& apply, Stats& stats) {
    if (!apply)
        throw std::invalid_argument("short product callback is empty");
    Schedule schedule = compile(k);
    if (x.size() > (std::size_t{1} << 22) / schedule.labels)
        throw std::length_error("short product exceeds the explicit state budget");
    stats = {};
    stats.labels = schedule.labels;
    stats.steps = schedule.steps.size();
    stats.implicit = !schedule.explicit_graph;
    for (const Step& step : schedule.steps) {
        stats.terms += step.terms.size();
        if (step.kind == Step::Kind::shear)
            ++stats.shears;
        else
            ++stats.permutations;
        for (const Term& term : step.terms)
            stats.max_factors =
                std::max(stats.max_factors, static_cast<std::size_t>(std::popcount(term.factors)));
    }
    std::vector<Vec> state(schedule.labels, Vec(x.size()));
    state[0] = x;
    for (const Step& step : schedule.steps) {
        if (step.kind == Step::Kind::signed_permutation) {
            std::vector<Vec> next(schedule.labels, Vec(x.size()));
            for (const Term& t : step.terms) {
                if (t.source >= schedule.labels || t.target >= schedule.labels)
                    throw std::logic_error("short permutation label outside graph");
                for (std::size_t j = 0; j < x.size(); ++j)
                    next[t.target][j] = t.weight * state[t.source][j];
            }
            state.swap(next);
        } else {
            // The rising edges have disjoint source and target labels.
            for (const Term& t : step.terms) {
                if (t.source >= schedule.labels || t.target >= schedule.labels)
                    throw std::logic_error("short shear label outside graph");
                Vec contribution = apply(t.factors, state[t.source]);
                ++stats.callback_calls;
                if (contribution.size() != x.size())
                    throw std::invalid_argument("short product callback dimension mismatch");
                for (std::size_t j = 0; j < x.size(); ++j)
                    state[t.target][j] += t.weight * contribution[j];
            }
        }
    }
    return state[schedule.output_label];
}

} // namespace alman::shorts
