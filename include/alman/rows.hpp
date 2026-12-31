#pragma once
#include "types.hpp"
namespace alman::rows {
using Vec = alman::Vec;
using Apply = std::function<Vec(Index, const Vec&)>;
using Cube = std::vector<Vec>;
// Add [weight<=limit] T [weight<=limit] source to destination.
// rising selects U, false selects D.
using SumApply = std::function<void(bool, Index, const Cube&, Cube&)>;
struct Stats {
    static constexpr Index automatic = std::numeric_limits<Index>::max();
    Index retained_low = automatic, retained_high = automatic, chosen_subset = automatic;
    Index subset_count = 0, retained_count = 0, projected_entries = 0;
    Index map_calls = 0, sum_calls = 0, batch_height = 0, delta_calls = 0, peak_cube_words = 0;
    double discarded_l2 = 0;
};
Vec product(Index count, const Vec&, const Apply& exact, Stats&, const SumApply& sum = {});
Vec corrected(Index count, const Vec&, const Apply& exact, const Apply& triangular, Index height,
              Stats&, const SumApply& exact_sum = {}, const SumApply& triangular_sum = {});
} // namespace alman::rows
