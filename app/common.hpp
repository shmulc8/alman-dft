#pragma once
#include "alman/cyclic.hpp"
#include <chrono>
#include <charconv>
#include <iomanip>
#include <iostream>
#include <random>
#include <string_view>
namespace app {
using namespace alman;
using dyadic::Mode;
using Clock = std::chrono::steady_clock;
inline double ns(Clock::time_point from) {
    return std::chrono::duration<double, std::nano>(Clock::now() - from).count();
}
inline Index number(std::string_view text) {
    Index n = 0;
    auto [p, ec] = std::from_chars(text.data(), text.data() + text.size(), n);
    need(ec == std::errc{} && p == text.data() + text.size(), "expected a nonnegative integer");
    return n;
}
inline Vec input(Index n, Index seed) {
    std::mt19937_64 g(seed);
    auto next = [&] { return double(g() >> 11) * 0x1p-52 - 1.; };
    Vec x(n);
    for (auto& z : x)
        z = {next(), next()};
    return x;
}
inline const char* name(Mode m) {
    switch (m) {
    case Mode::Cells:
        return "cells";
    case Mode::Folded:
        return "folded";
    case Mode::Shared:
        return "shared";
    case Mode::Stream:
        return "stream";
    }
    throw std::invalid_argument("bad mode");
}
inline Mode mode(std::string_view m) {
    for (auto q : {Mode::Cells, Mode::Folded, Mode::Shared, Mode::Stream})
        if (m == name(q))
            return q;
    throw std::invalid_argument("mode must be cells, folded, shared or stream");
}
inline void describe(std::ostream& out, const dyadic::Stats& s) {
    auto& g = s.g;
    out << "paired_calls=" << s.calls << " pairs=" << s.pairs << " unpaired_axes=" << s.unpaired
        << " row_sums=" << s.sum_calls << " delta=" << s.delta_calls
        << " changes=" << s.shared_changes << " shifts=" << s.shifts << "\nG_levels=" << g.levels
        << " G_depth=" << g.max_depth << " fused_levels=" << g.fused_levels
        << " main=" << g.main_terms << " erasures=" << g.erasure_terms
        << " gamma_edges=" << g.gamma_edges << " cell_directions=" << g.cell.directions
        << " folded_K=" << g.cell.folded_phases
        << " folded_derivatives=" << g.cell.implicit_derivatives
        << " triangular_rows=" << g.cell.triangular_rows << "\nmax_plane_words=" << s.max_data_words
        << " max_control_state_words=" << s.max_control_words
        << " max_cell_state_words=" << g.cell.max_cell_words << "\n";
}
inline void describe(std::ostream& out, const cyclic::Stats& s) {
    out << "blocks=" << s.reductions << " crt_permutations=" << s.good_permutations
        << " forward_tiles=" << s.tiles_in << " inverse_tiles=" << s.tiles_out
        << " max_spectral_array_words=" << s.max_spectral_words
        << " signed_additions=" << s.sign_projections << "\n";
    describe(out, s.dyadic);
}
inline Vec direct(const Vec& x) {
    need(x.size() <= 4096, "direct validation over 4096 samples is disabled");
    Vec y(x.size());
    using Z = std::complex<long double>;
    std::vector<Z> coeff(x.size());
    for (Index i = 0; i < x.size(); i++)
        coeff[i] = std::polar(1.L, -2 * std::numbers::pi_v<long double> * i / x.size());
    for (Index j = 0; j < x.size(); j++) {
        Z sum{};
        for (Index k = 0; k < x.size(); k++)
            sum += Z(x[k]) * coeff[(j * k) % x.size()];
        y[j] = C(sum);
    }
    return y;
}
inline Vec direct_pair(const Vec& x, Index m) {
    Vec y = x;
    for (Index pitch : {Index(1), m})
        for (Index j = 0; j < x.size(); j++)
            if ((j / pitch) % m == 0) {
                Vec t(m);
                for (Index k = 0; k < m; k++)
                    t[k] = y[j + k * pitch];
                t = direct(t);
                for (Index k = 0; k < m; k++)
                    y[j + k * pitch] = t[k];
            }
    return y;
}
} // namespace app
