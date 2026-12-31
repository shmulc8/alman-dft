#pragma once
#include "cell.hpp"
#include "majority.hpp"
namespace alman::phase {
// Each column lists signed multiples of the first frequency in each pair.
// A zero means both frequencies in that position are padding.
using Column = std::vector<int>;
using Columns = std::vector<Column>;
struct Stats {
    cell::Stats cell;
    Index levels = 0, max_depth = 0, main_terms = 0, erasure_terms = 0, live_children = 0;
    Index gamma_edges = 0, matched_products = 0, folded_slots = 0, lists = 0;
    Index max_live_columns = 0, fused_levels = 0;
};
struct Config {
    bool physical = false;
    bool expand_gamma = false;
    Index erasures = 1;
    bool triangular = false;
    bool mixed = false;
    Index first_eta = 0, eta_rows = 0;
};
struct Edge {
    Index left, right;
    Transform map;
};
// Appendix G. The expanded form operates on an arbitrary tensor of dirty
// controls. The contracted form computes one data block.
Vec match(const Vec&, const std::vector<Edge>&, const std::vector<Transform>& left,
          const std::vector<Transform>& right, Stats&, bool expanded);
struct Network {
    Shape orders;
    Transform fourier;
    Config cfg;
    Stats& stats;
    Network(Shape, Transform, Config, Stats&);
    Vec apply(const Vec& data, const Columns& columns) const;
    Vec powers(const Vec& data, const Column& powers) const;

  private:
    Vec run(const Vec& data, const Columns&, Index depth) const;
    Vec factor(const Vec&, Index axis, int exponent, char kind) const;
    Vec slot(const Vec&, const Column&, char kind) const;
};
} // namespace alman::phase
