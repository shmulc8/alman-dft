#pragma once
#include "alman/dyadic.hpp"
namespace alman::dyadic {
// Change the second coordinate of one or more square planes in-place.
void change_axis(Vec& data, Index m, bool inverse, walsh::Stats&);
// Persistent schedule of the mixed (u,eta) representation. Pair order
// controls only array indices, so the entire permutation is reusable.
class Kernel {
    struct Stage {
        Index stride, half;
        Vec roots;
    };
    Index n_, pairs_ = 0, single_ = 0, side_ = 0;
    Vec roots_;
    Shape rotations_;
    template <Index Side> void square(const C* input, C* x, C* tmp) const;
    Shape first_, shift_, last_;
    std::vector<Stage> forward_, back_;
    Vec diagonal_;
    static void butterflies(C*, Index, const std::vector<Stage>&);

  public:
    explicit Kernel(const Shape& dims);
    void execute(Vec& tiles, Stats&, Vec& scratch, const C* square_input = nullptr) const;
    void execute(Vec& tiles, Stats& st) const {
        Vec scratch;
        execute(tiles, st, scratch);
    }
};
}
