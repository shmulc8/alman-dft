#pragma once

#include <complex>
#include <cstddef>
#include <vector>

namespace alman::sorting {

using Vec = std::vector<std::complex<double>>;

struct Stats {
    std::size_t bits = 0;
    std::size_t cut = 0;
    std::size_t entries = 0;
    std::size_t gates = 0;
    std::size_t peak_words = 0;
    bool implicit = true;
};

// Return (I-B_cut)x in the original subset-coordinate basis.  B_cut is the
// Appendix-B sorted diagonal: in the columns v_S of the subset-sum matrix Z,
// it has diagonal one exactly when |S| >= cut.
Vec low(std::size_t bits, std::size_t cut, const Vec& x, Stats& stats);

// Layout [time][slot][subset]. Each time has n slots of 2^n complex values.
Vec batch(std::size_t bits, const Vec& x, Stats& stats);
Vec low_via_sorting(std::size_t bits, std::size_t cut, const Vec& x, Stats& stats);
} // namespace alman::sorting
