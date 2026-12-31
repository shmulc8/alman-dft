#pragma once
#include "types.hpp"
#include "sparse.hpp"
namespace alman::walsh {
struct Stats {
    Index transforms = 0, intervals = 0, explicit_shears = 0, sorting_batches = 0;
    Index cube_passes = 0, sparse_calls = 0, sparse_entries = 0, sync_steps = 0, sync_cubes = 0,
          butterflies = 0;
};
struct Config {
    Index height = 0, copy = 0;
    bool explicit_path = false;
    sparse::Strategy sparse = sparse::Strategy::Direct;
};
// One retained copy of §4.
Vec subset(const Vec&, Stats&, Config = {});
Vec hadamard(const Vec&, Stats&, Config = {});
// The exact initial algorithm in §7.3. Factor zero is fastest.
Vec synchronized(Vec, const Shape&, Stats&, Config = {});
} // namespace alman::walsh
