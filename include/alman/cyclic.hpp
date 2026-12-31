#pragma once
#include "dyadic.hpp"
#include <memory>
namespace alman::cyclic {
struct Config {
    dyadic::Config dyadic;
    Index central_levels = 1;
    Index joint_axes = 2;
    bool good_first = false;
};
struct Stats {
    dyadic::Stats dyadic;
    Index reductions = 0, good_permutations = 0, tiles_in = 0, tiles_out = 0, products = 0;
    Index max_spectral_words = 0, max_tile = 0, kernel_vectors = 0, constants = 0;
    Index sign_projections = 0, restored_changes = 0, elementary_shears = 0, split_shears = 0;
};
Index length(Index order, bool central);
Shape prime_powers(Index n);
// Stats belongs to the caller and must outlive the plan. Reset it after
// construction to separate constant generation from input-dependent work.
class Plan {
    struct Impl;
    std::shared_ptr<Impl> p_;

  public:
    Plan(Index n, Config cfg, Stats&);
    Vec operator()(const Vec&) const;
    // Literal §7.2 outer layer. The inner transforms use the same recursive
    // plan and numerical constants as the projected tile executor.
    std::pair<Vec, Vec> reversible(Vec x, Vec z) const;
    // Synchronized B_a tensor B_b over four arbitrary CRT copies.
    Vec four_copies(const Vec& data) const;
    Index order() const;
    std::string describe() const;
};
} // namespace alman::cyclic
