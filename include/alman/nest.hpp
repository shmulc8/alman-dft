#pragma once
#include "types.hpp"
namespace alman::nest {
struct Stats {
    Index swaps = 0, short_shears = 0, factors = 0, work_order = 0;
};
// Appendix F.1 at finite orders. Layout is [external 0, ..., external k-1,
// work] in increasing stride. Every work label may have independent data.
Vec apply(Index order, const std::vector<Vec>& matrices, Vec data, Stats&);
} // namespace alman::nest
