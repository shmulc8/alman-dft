#include "alman/short.hpp"

#include <cassert>
#include <bit>
#include <cmath>
#include <iostream>
#include <stdexcept>

using alman::shorts::Scalar;
using alman::shorts::Vec;

static Vec apply_controls(std::uint64_t mask, const Vec& x) {
    Vec y = x;
    for (std::size_t i = 0; i < y.size(); ++i)
        if ((mask >> i) & 1)
            y[i] = -y[i];
    return y;
}

static Vec apply_disjoint_swaps(std::uint64_t mask, const Vec& x) {
    Vec y = x;
    for (std::size_t i = 0; i < 2; ++i) {
        if ((mask >> i) & 1) {
            std::swap(y[2 * i], y[2 * i + 1]);
        }
    }
    return y;
}

static void check_product(std::size_t k) {
    Vec x{{1, 2}, {3, -1}, {-2, 4}, {5, 1}};
    alman::shorts::Stats stats;
    Vec got = alman::shorts::product(k, x, apply_controls, stats);
    Vec expected = apply_controls((std::uint64_t{1} << k) - 1, x);
    assert(got == expected);
    assert(k == 0 || stats.callback_calls > 0);
    assert(stats.labels == (stats.implicit ? 2 : (std::size_t{1} << k)));
    if (stats.implicit)
        assert(stats.max_factors <= 1);
}

static void check_schedule() {
    auto s = alman::shorts::compile(3);
    assert(s.explicit_graph && s.labels == 8 && s.steps.size() == 21);
    bool saw_shear = false, saw_restore = false, saw_zero = false;
    for (const auto& step : s.steps) {
        saw_shear |= step.kind == alman::shorts::Step::Kind::shear;
        saw_restore |= step.describe == "restore control labels";
        for (const auto& term : step.terms)
            saw_zero |= term.factors == 0;
    }
    assert(saw_shear && saw_restore && saw_zero);
    auto large = alman::shorts::compile(40);
    assert(!large.explicit_graph && large.labels == 2 && large.output_label == 0 &&
           large.steps.size() == 9 * 40);
    for (const auto& step : large.steps)
        if (step.kind == alman::shorts::Step::Kind::shear) {
            assert(step.terms.size() == 1 && step.terms[0].source == 0 &&
                   step.terms[0].target == 1 && std::popcount(step.terms[0].factors) == 1);
        }
}

static void check_non_diagonal_involutions() {
    Vec x{{1, 0}, {2, 0}, {3, 0}, {4, 0}};
    alman::shorts::Stats stats;
    Vec got = alman::shorts::product(2, x, apply_disjoint_swaps, stats);
    assert(got[0] == Scalar(2, 0) && got[1] == Scalar(1, 0));
    assert(got[2] == Scalar(4, 0) && got[3] == Scalar(3, 0));
}

static void check_dirty_reused_register() {
    auto schedule = alman::shorts::compile(13);
    std::vector<Vec> state(2, Vec{{1, 2}, {3, 4}});
    Vec dirty{{-5, 1}, {7, -2}};
    state[1] = dirty;
    Vec expected = state[0];
    for (std::size_t bit = 0; bit < 13; ++bit)
        expected = apply_controls(std::uint64_t{1} << bit, expected);
    for (const auto& step : schedule.steps) {
        if (step.kind == alman::shorts::Step::Kind::signed_permutation) {
            std::vector<Vec> next(2);
            for (const auto& term : step.terms) {
                next[term.target] = state[term.source];
                for (auto& z : next[term.target])
                    z *= term.weight;
            }
            state = std::move(next);
        } else {
            auto old = state;
            for (const auto& term : step.terms) {
                auto contribution = apply_controls(term.factors, old[term.source]);
                for (std::size_t i = 0; i < contribution.size(); ++i)
                    state[term.target][i] += term.weight * contribution[i];
            }
        }
    }
    Vec dirty_expected = dirty;
    for (std::size_t bit = 0; bit < 13; ++bit)
        dirty_expected = apply_controls(std::uint64_t{1} << bit, dirty_expected);
    if (!(state[0] == expected && state[1] == dirty_expected))
        std::cerr << "dirty mismatch out=" << state[0][0] << ',' << state[0][1]
                  << " scratch=" << state[1][0] << ',' << state[1][1] << " expect=" << expected[0]
                  << ',' << expected[1] << '\n';
    assert(state[0] == expected && state[1] == dirty_expected);
}

static void check_bad_inputs() {
    bool threw = false;
    try {
        (void)alman::shorts::compile(64);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
    threw = false;
    try {
        alman::shorts::Stats s;
        (void)alman::shorts::product(1, Vec{{1, 0}}, {}, s);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
}

int main() {
    check_schedule();
    check_product(0);
    check_product(1);
    check_product(3);
    check_product(12);
    check_product(13);
    check_product(63);
    check_non_diagonal_involutions();
    check_dirty_reused_register();
    check_bad_inputs();
    std::cout << "PASS short-product schedules, controls, implicit path and guards\n";
}
