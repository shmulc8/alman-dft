#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace alman::shorts {

using Scalar = std::complex<double>;
using Vec = std::vector<Scalar>;

struct Stats {
    std::size_t labels = 0;
    std::size_t steps = 0;
    std::size_t terms = 0;
    std::size_t shears = 0;
    std::size_t permutations = 0;
    std::size_t callback_calls = 0;
    std::size_t max_factors = 0;
    bool implicit = false;
};

struct Term {
    std::size_t source = 0;
    std::size_t target = 0;
    double weight = 0;
    std::uint64_t factors = 0;
};

struct Step {
    enum class Kind { shear, signed_permutation };
    Kind kind = Kind::shear;
    std::vector<Term> terms;
    std::string describe;
};

struct Schedule {
    std::size_t controls = 0;
    std::size_t labels = 1;
    std::size_t output_label = 0;
    bool explicit_graph = true;
    std::vector<Step> steps;
};

// Keep all control labels through k=12. Larger products use a sequence
// of one-bit Whitehead identities, each on the same two labels.
Schedule compile(std::size_t k);

using Apply = std::function<Vec(std::uint64_t mask, const Vec&)>;

Vec product(std::size_t k, const Vec& x, const Apply& apply, Stats& stats);

} // namespace alman::shorts
