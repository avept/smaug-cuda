#pragma once

#include "smaug/math/mod.hpp"
#include "smaug/math/poly.hpp"

#include <array>
#include <cstdint>

namespace smaug::test {

// Independent negacyclic product: explicit convolution followed by x^256 = -1.
// This routine does not call the production schoolbook multiplier.
template <std::uint16_t Modulus>
Poly<Modulus> oracle_mul(const Poly<Modulus>& lhs, const Poly<Modulus>& rhs) {
  std::array<std::int64_t, 511> conv{};
  for (std::size_t i = 0; i < kDegree; ++i) {
    for (std::size_t j = 0; j < kDegree; ++j) {
      conv[i + j] += static_cast<std::int64_t>(lhs.coeffs[i]) * static_cast<std::int64_t>(rhs.coeffs[j]);
    }
  }
  Poly<Modulus> out;
  for (std::size_t k = 0; k < kDegree; ++k) {
    std::int64_t acc = conv[k];
    if (k + kDegree < conv.size()) {
      acc -= conv[k + kDegree];
    }
    out.coeffs[k] = math::normalize(acc, Modulus);
  }
  return out;
}

}  // namespace smaug::test
