#pragma once
#include "types.hpp"
#include <array>
namespace alman::cell {
struct Stats {
    Index implicit_derivatives = 0, zero_orbits = 0, live_orbits = 0;
    Index directions = 0, cell_rows = 0, triangular_rows = 0, physical_phases = 0;
    Index folded_phases = 0, c_branches = 0, e_branches = 0, max_cell_words = 0;
};
enum class Pulse { K, Cstep, Jump };
// One or two planes, with an arbitrary contiguous range of eta frequencies.
Vec mixed_slice(Index m, const Vec& x, Index first, int p, Pulse op, bool triangular, Stats&);
struct Pair {
    Index m, n;
    Transform fourier;
    Stats& stats;
    using Direction = std::array<int, 3>;
    explicit Pair(Index order, Transform transform, Stats& s);
    Index physical_size() const;
    Vec displacement(const Vec& state, Direction c, int exponent = 1,
                     bool triangular = false) const;
    Vec triple(const Vec& state, int exponent = 1, bool triangular = false) const;
    Vec physical(const Vec& data, int exponent = 1, bool triangular = false) const;
    Vec folded(const Vec& data, int exponent = 1, bool triangular = false) const;
    Vec project(const Vec& data, int exponent, bool erase, bool use_cells,
                bool triangular = false) const;

  private:
    Vec dual(const Vec&, int, Pulse) const;
    Vec embed(const Vec& data, bool triangular) const;
    Vec read(const Vec& state, bool triangular) const;
};
}
