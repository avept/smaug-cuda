#pragma once

#include "smaug/level.hpp"
#include "smaug/math/mod.hpp"
#include "smaug/math/poly.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace smaug {

// Ternary polynomial stored as degree indices.
// indices[0, neg_start) are the degrees of +1, ascending.
// indices[neg_start, weight) are the degrees of -1, descending.
// That stacking matches the historical secret-key byte order.
struct SparsePoly {
  static constexpr std::size_t kMaxWeight = 70;
  std::array<std::uint8_t, kMaxWeight> indices{};
  std::uint8_t weight = 0;
  std::uint8_t neg_start = 0;
};

inline bool operator==(const SparsePoly& lhs, const SparsePoly& rhs) {
  if (lhs.weight != rhs.weight || lhs.neg_start != rhs.neg_start) {
    return false;
  }
  for (std::uint8_t i = 0; i < lhs.weight; ++i) {
    if (lhs.indices[i] != rhs.indices[i]) {
      return false;
    }
  }
  return true;
}

inline int sparse_sign_at(const SparsePoly& poly, std::uint8_t position) {
  return position < poly.neg_start ? 1 : -1;
}

// Build the historical index layout from signed coefficients in {-1, 0, +1}.
inline bool sparse_from_signed(const std::array<std::int8_t, kDegree>& coeffs, std::size_t weight,
                               SparsePoly& out) {
  if (weight > SparsePoly::kMaxWeight) {
    return false;
  }
  SparsePoly poly;
  poly.weight = static_cast<std::uint8_t>(weight);
  std::size_t positive = 0;
  std::size_t negative_cursor = weight;
  std::size_t seen = 0;
  for (std::size_t degree = 0; degree < kDegree; ++degree) {
    const std::int8_t value = coeffs[degree];
    if (value == 0) {
      continue;
    }
    if (value != 1 && value != -1) {
      return false;
    }
    ++seen;
    if (seen > weight) {
      return false;
    }
    if (value == 1) {
      poly.indices[positive++] = static_cast<std::uint8_t>(degree);
    } else {
      if (negative_cursor == 0) {
        return false;
      }
      --negative_cursor;
      poly.indices[negative_cursor] = static_cast<std::uint8_t>(degree);
    }
  }
  if (seen != weight || positive != negative_cursor) {
    return false;
  }
  poly.neg_start = static_cast<std::uint8_t>(positive);
  out = poly;
  return true;
}

inline std::array<std::int8_t, kDegree> sparse_to_signed(const SparsePoly& poly) {
  std::array<std::int8_t, kDegree> coeffs{};
  for (std::uint8_t i = 0; i < poly.weight; ++i) {
    coeffs[poly.indices[i]] = static_cast<std::int8_t>(sparse_sign_at(poly, i));
  }
  return coeffs;
}

template <std::uint16_t Modulus>
inline Poly<Modulus> sparse_to_dense(const SparsePoly& poly) {
  Poly<Modulus> out;
  const auto signs = sparse_to_signed(poly);
  for (std::size_t i = 0; i < kDegree; ++i) {
    if (signs[i] == 0) {
      continue;
    }
    out.coeffs[i] = math::normalize(static_cast<std::int64_t>(signs[i]), Modulus);
  }
  return out;
}

// a(x) * s(x) = sum_{i in P} x^i a(x) - sum_{j in N} x^j a(x), with x^n = -1.
template <std::uint16_t Modulus>
inline Poly<Modulus> poly_mul_sparse(const Poly<Modulus>& dense, const SparsePoly& sparse) {
  std::array<std::int64_t, kDegree> acc{};
  for (std::uint8_t term = 0; term < sparse.weight; ++term) {
    const int sign = sparse_sign_at(sparse, term);
    const std::size_t shift = sparse.indices[term];
    for (std::size_t j = 0; j < kDegree; ++j) {
      const std::int64_t contribution =
          static_cast<std::int64_t>(sign) * static_cast<std::int64_t>(dense.coeffs[j]);
      const std::size_t dest = j + shift;
      if (dest < kDegree) {
        acc[dest] += contribution;
      } else {
        // x^{n+r} = -x^r, so the wrapped term flips sign.
        acc[dest - kDegree] -= contribution;
      }
    }
  }
  Poly<Modulus> out;
  for (std::size_t i = 0; i < kDegree; ++i) {
    out.coeffs[i] = math::normalize(acc[i], Modulus);
  }
  return out;
}

// Row-major matrix of rank K. Entry (row, col) is at row * rank + col.
inline const PolyQ& matrix_at(const std::vector<PolyQ>& matrix, std::size_t rank, std::size_t row,
                              std::size_t col) {
  return matrix[row * rank + col];
}

template <std::uint16_t Modulus>
inline void matvec_dense(const std::vector<Poly<Modulus>>& matrix, std::size_t rank,
                         const std::vector<Poly<Modulus>>& vector, std::vector<Poly<Modulus>>& out,
                         bool transpose) {
  out.assign(rank, Poly<Modulus>{});
  for (std::size_t row = 0; row < rank; ++row) {
    Poly<Modulus> acc;
    for (std::size_t col = 0; col < rank; ++col) {
      const std::size_t src_row = transpose ? col : row;
      const std::size_t src_col = transpose ? row : col;
      acc = poly_add(acc, poly_mul_schoolbook(matrix[src_row * rank + src_col], vector[col]));
    }
    out[row] = acc;
  }
}

template <std::uint16_t Modulus>
inline void matvec_sparse(const std::vector<Poly<Modulus>>& matrix, std::size_t rank,
                          const std::vector<SparsePoly>& vector, std::vector<Poly<Modulus>>& out,
                          bool transpose) {
  out.assign(rank, Poly<Modulus>{});
  for (std::size_t row = 0; row < rank; ++row) {
    Poly<Modulus> acc;
    for (std::size_t col = 0; col < rank; ++col) {
      const std::size_t src_row = transpose ? col : row;
      const std::size_t src_col = transpose ? row : col;
      acc = poly_add(acc, poly_mul_sparse(matrix[src_row * rank + src_col], vector[col]));
    }
    out[row] = acc;
  }
}

template <std::uint16_t Modulus>
inline Poly<Modulus> inner_sparse(const std::vector<Poly<Modulus>>& lhs,
                                  const std::vector<SparsePoly>& rhs) {
  Poly<Modulus> acc;
  const std::size_t rank = lhs.size();
  for (std::size_t i = 0; i < rank; ++i) {
    acc = poly_add(acc, poly_mul_sparse(lhs[i], rhs[i]));
  }
  return acc;
}

}  // namespace smaug
