#pragma once
#include "alman/cyclic.hpp"
namespace alman::cyclic::detail {
// One step on B_r. Each disjoint slice is a Fourier matrix between
// weighted input and output coordinates of the two copies.
struct Slice {
    Shape from, to;
    Vec pre, post;
};
using Round = std::vector<Slice>;
struct AxisProgram {
    Index r;
    std::vector<Round> rounds;
    explicit AxisProgram(Index order) : r(order) {}
    void append(Round);
    void weighted(const Shape&, const Vec&);
    void addition(bool first_source, double scale, bool reverse, const Vec& chirp, Index m,
                  Index bins, const std::function<C(Index, Index, Index)>& weight, Stats&);
    void finish();
};
// Tensor two entire instruction streams, synchronizing equal Fourier
// factors wherever their supports intersect.
Vec evaluate(const AxisProgram&, const AxisProgram&, Vec, dyadic::Config, Stats&);
}
