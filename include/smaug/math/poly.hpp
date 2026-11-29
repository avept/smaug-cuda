#pragma once

#include "smaug/level.hpp"
#include "smaug/math/mod.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace smaug {

template <std::uint16_t Modulus>
struct Poly {
  static constexpr std::uint16_t modulus = Modulus;
  static constexpr std::size_t degree = kDegree;
  std::array<std::uint16_t, kDegree> coeffs{};

  std::uint16_t& operator[](std::size_t index) { return coeffs[index]; }
  const std::uint16_t& operator[](std::size_t index) const { return coeffs[index]; }
};

using PolyQ = Poly<kModulusQ>;
using PolyP = Poly<kModulusP>;
using PolyT = Poly<kModulusT>;

inline bool operator==(const PolyQ& lhs, const PolyQ& rhs) { return lhs.coeffs == rhs.coeffs; }
inline bool operator==(const PolyP& lhs, const PolyP& rhs) { return lhs.coeffs == rhs.coeffs; }
inline bool operator==(const PolyT& lhs, const PolyT& rhs) { return lhs.coeffs == rhs.coeffs; }

template <std::uint16_t Modulus>
inline bool poly_equal(const Poly<Modulus>& lhs, const Poly<Modulus>& rhs) {
  return lhs.coeffs == rhs.coeffs;
}

template <std::uint16_t Modulus>
inline Poly<Modulus> poly_zero() {
  return {};
}

template <std::uint16_t Modulus>
inline Poly<Modulus> poly_monomial(std::size_t exponent, std::uint16_t coefficient = 1) {
  Poly<Modulus> poly;
  poly.coeffs[exponent % kDegree] = math::normalize(static_cast<std::int64_t>(coefficient), Modulus);
  return poly;
}

template <std::uint16_t Modulus>
inline Poly<Modulus> poly_add(const Poly<Modulus>& lhs, const Poly<Modulus>& rhs) {
  Poly<Modulus> out;
  for (std::size_t i = 0; i < kDegree; ++i) {
    out.coeffs[i] = math::add_mod(lhs.coeffs[i], rhs.coeffs[i], Modulus);
  }
  return out;
}

template <std::uint16_t Modulus>
inline Poly<Modulus> poly_sub(const Poly<Modulus>& lhs, const Poly<Modulus>& rhs) {
  Poly<Modulus> out;
  for (std::size_t i = 0; i < kDegree; ++i) {
    out.coeffs[i] = math::sub_mod(lhs.coeffs[i], rhs.coeffs[i], Modulus);
  }
  return out;
}

template <std::uint16_t Modulus>
inline Poly<Modulus> poly_neg(const Poly<Modulus>& value) {
  Poly<Modulus> out;
  for (std::size_t i = 0; i < kDegree; ++i) {
    out.coeffs[i] = math::neg_mod(value.coeffs[i], Modulus);
  }
  return out;
}

// Negacyclic schoolbook product in Z_M[x]/(x^256+1).
// One output coefficient sums 256 products. For M=1024 the accumulator bound
// 256*1023*1023 fits in signed 32-bit; int64 is used so the same routine is safe
// for every supported modulus.
template <std::uint16_t Modulus>
inline Poly<Modulus> poly_mul_schoolbook(const Poly<Modulus>& lhs, const Poly<Modulus>& rhs) {
  Poly<Modulus> out;
  for (std::size_t k = 0; k < kDegree; ++k) {
    std::int64_t acc = 0;
    for (std::size_t i = 0; i <= k; ++i) {
      acc += static_cast<std::int64_t>(lhs.coeffs[i]) * static_cast<std::int64_t>(rhs.coeffs[k - i]);
    }
    for (std::size_t i = k + 1; i < kDegree; ++i) {
      acc -= static_cast<std::int64_t>(lhs.coeffs[i]) *
             static_cast<std::int64_t>(rhs.coeffs[kDegree + k - i]);
    }
    out.coeffs[k] = math::normalize(acc, Modulus);
  }
  return out;
}

}  // namespace smaug
