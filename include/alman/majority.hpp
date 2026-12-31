#pragma once
#include <compare>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace alman::majority {

struct Dyadic {
    std::int64_t numerator{};
    unsigned denominator_power{};
    double value() const;
};
struct Variable {
    std::size_t row{}, column{};
    friend auto operator<=>(const Variable&, const Variable&) = default;
};
struct Term {
    Dyadic coefficient;
    std::vector<Variable> variables;
};
struct Expansion {
    Dyadic constant;
    std::vector<Term> terms;
    std::vector<Term> low_support_terms;
};

// Constructs the finite multilinear walk from Appendix E.1.  Rows are numbered
// from zero; h is deliberately finite and no padded matrix is allocated.
std::vector<Term> polynomial(std::size_t q, std::size_t h);
Expansion expand_one_minus_z(std::size_t q, std::size_t h, std::size_t erasure_threshold);
}
