#include "alman/majority.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <map>
#include <stdexcept>

namespace alman::majority {
namespace {
using Key = std::vector<Variable>;
using Polynomial = std::map<Key, Dyadic>;

Dyadic normalize(std::int64_t n, unsigned p) {
    if (!n)
        return {};
    while (p && !(n & 1)) {
        n /= 2;
        --p;
    }
    return {n, p};
}
Dyadic add(Dyadic a, Dyadic b) {
    unsigned p = std::max(a.denominator_power, b.denominator_power);
    auto scale = [p](Dyadic t) {
        return t.numerator * (std::int64_t{1} << (p - t.denominator_power));
    };
    return normalize(scale(a) + scale(b), p);
}
Dyadic neg(Dyadic a) {
    return {-a.numerator, a.denominator_power};
}
Dyadic multiply(Dyadic a, Dyadic b) {
    return normalize(a.numerator * b.numerator, a.denominator_power + b.denominator_power);
}

void put(Polynomial& p, Key key, Dyadic value) {
    if (!value.numerator)
        return;
    auto [entry, inserted] = p.try_emplace(std::move(key), value);
    if (!inserted) {
        entry->second = add(entry->second, value);
        if (!entry->second.numerator)
            p.erase(entry);
    }
}

// Walsh coefficients of majority on {-1,+1}^rows, with zero for a tie.
// Bit 0 represents the assignment -1, so a difference is right minus left.
// The transform is integral until the final division by 2^rows.
Polynomial majority(std::size_t rows, std::size_t column) {
    const std::size_t count = std::size_t{1} << rows;
    std::vector<std::int64_t> coeff(count);
    for (std::size_t mask = 0; mask < count; mask++) {
        int sum = 2 * std::popcount(mask) - int(rows);
        coeff[mask] = (sum > 0) - (sum < 0);
    }
    for (std::size_t step = 1; step < count; step *= 2) {
        for (std::size_t j = 0; j < count; j++)
            if (!(j & step)) {
                auto a = coeff[j], b = coeff[j + step];
                coeff[j] = a + b;
                coeff[j + step] = b - a;
            }
    }
    Polynomial out;
    for (std::size_t mask = 0; mask < count; mask++)
        if (coeff[mask]) {
            Key key;
            for (auto bits = mask; bits; bits &= bits - 1)
                key.push_back({std::size_t(std::countr_zero(bits)), column});
            put(out, std::move(key), normalize(coeff[mask], unsigned(rows)));
        }
    return out;
}

Polynomial walk(std::size_t q, std::size_t h, std::size_t column) {
    if (!q)
        return {{Key{}, Dyadic{1, 0}}};
    Polynomial out;
    // Each following column requires at least one row. Restricting the
    // cut to h-q+1 prunes precisely the empty continuations.
    for (std::size_t cut = 1; cut <= h - q + 1; cut++) {
        auto prefix = majority(cut, column);
        for (auto& [key, v] : majority(cut - 1, column))
            put(prefix, key, neg(v));
        auto suffix = walk(q - 1, h - cut, column + 1);
        for (auto& [left, a] : prefix)
            for (auto& [right, b] : suffix) {
                Key key = left;
                for (auto var : right)
                    key.push_back({var.row + cut, var.column});
                put(out, std::move(key), multiply(a, b));
            }
    }
    return out;
}
}

double Dyadic::value() const {
    return std::ldexp(static_cast<double>(numerator), -static_cast<int>(denominator_power));
}
std::vector<Term> polynomial(std::size_t q, std::size_t h) {
    if (h > 9 || q > 5)
        throw std::length_error("bounded live polynomial supports q<=5 and h<=9");
    if (h < q)
        throw std::invalid_argument("h must be at least q");
    std::vector<Term> out;
    for (auto& [key, v] : walk(q, h, 0))
        out.push_back({v, key});
    return out;
}
Expansion expand_one_minus_z(std::size_t q, std::size_t h, std::size_t e) {
    Expansion out;
    Polynomial terms;
    for (auto& term : polynomial(q, h)) {
        auto count = std::size_t{1} << term.variables.size();
        for (std::size_t subset = 0; subset < count; subset++) {
            Key key;
            for (auto bits = subset; bits; bits &= bits - 1)
                key.push_back(term.variables[std::countr_zero(bits)]);
            auto v = term.coefficient;
            put(terms, std::move(key), (std::popcount(subset) & 1) ? neg(v) : v);
        }
    }
    for (auto& [key, c] : terms) {
        if (key.empty())
            out.constant = c;
        else if (key.size() > e)
            out.terms.push_back({c, key});
        else
            out.low_support_terms.push_back({c, key});
    }
    return out;
}
} // namespace alman::majority
