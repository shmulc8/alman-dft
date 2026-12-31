#pragma once
#include "types.hpp"
namespace alman::sparse {
struct Entry {
    Index row, col;
    C value;
};
enum class Strategy { Direct, Cube };
struct Stats {
    Index entries = 0, degree = 0, grid_words = 0, grid_moves = 0, cube_passes = 0, visited = 0;
};
Vec apply(Index n, const std::vector<Entry>&, const Vec& x, Stats&,
          Strategy method = Strategy::Direct);
} // namespace alman::sparse
