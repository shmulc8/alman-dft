#pragma once
#include "phase.hpp"
#include <memory>
#include "rows.hpp"
#include "short.hpp"
#include "walsh.hpp"
namespace alman::dyadic {
enum class Mode { Cells, Folded, Shared, Stream };
struct Config {
    Mode mode = Mode::Stream;
    Index rows = 0;
    bool expand_gamma = false;
    bool correct = true;
    bool explicit_leaf = false;
    Index stripe_words = 1024;
};
struct Stats {
    phase::Stats g;
    walsh::Stats base;
    Index calls = 0, pairs = 0, unpaired = 0, whitehead_shears = 0, corrected_passes = 0;
    Index row_calls = 0, sum_calls = 0, delta_calls = 0, shifts = 0, shared_changes = 0;
    Index max_control_words = 0, max_data_words = 0, compiled_leaves = 0, work_swaps = 0;
};
// Inputs store the u,v coordinates of every pair consecutively, u fastest.
// The lower-level batch entry accepts arbitrary initial sign, row and
// triangular copy labels, each carrying an independent plane.
class Kernel;
class Pairs {
    std::shared_ptr<const Kernel> kernel_;
    Shape m_, stride_;
    Config cfg_;
    Stats& st_;
    Index n_ = 1, g_ = 0, slots_ = 0, signs_ = 1, controls_ = 1, copies_ = 1, block_ = 1;
    shorts::Schedule schedule_;
    Vec h1_;
    Index first_eta_ = 0, eta_rows_ = 0;
    bool striped() const;
    Vec stripes(const Vec&) const;
    Vec leaf(const Vec&) const;
    Vec change(Vec, bool) const;
    Vec translate(const Vec&, Index mask, Index sign) const;
    Vec w(const Vec&, Index mask, bool tri) const;
    Vec row(const Vec&, Index r, const shorts::Step&, bool tri) const;
    Vec layers(Vec) const;
    Vec diagonals(Vec, bool) const;
    Vec reflect(Vec, bool) const;

  public:
    Pairs(Shape orders, Config cfg, Stats& stats);
    Index batch_words() const;
    Index plane() const {
        return n_;
    }
    Vec batch(Vec) const;
    Vec apply(const Vec&) const;
    // A streamed square can write directly into caller-owned storage.
    // All modes accept input and output that refer to the same vector.
    void apply_into(const Vec& input, Vec& output) const;
};
Vec tensor(Vec, const Shape&, Config, Stats&);
} // namespace alman::dyadic
