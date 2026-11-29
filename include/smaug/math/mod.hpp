#pragma once

#include <cstdint>
#include <limits>

namespace smaug::math {

// Canonical residue in [0, modulus). Division truncates toward zero, so negative
// remainders are corrected. The modulus must be positive and fit in uint16_t.
inline constexpr std::uint16_t normalize(std::int64_t value, std::uint16_t modulus) {
  const std::int64_t mod = static_cast<std::int64_t>(modulus);
  std::int64_t residue = value % mod;
  if (residue < 0) {
    residue += mod;
  }
  return static_cast<std::uint16_t>(residue);
}

inline constexpr std::uint16_t add_mod(std::uint16_t lhs, std::uint16_t rhs, std::uint16_t modulus) {
  return normalize(static_cast<std::int64_t>(lhs) + static_cast<std::int64_t>(rhs), modulus);
}

inline constexpr std::uint16_t sub_mod(std::uint16_t lhs, std::uint16_t rhs, std::uint16_t modulus) {
  return normalize(static_cast<std::int64_t>(lhs) - static_cast<std::int64_t>(rhs), modulus);
}

inline constexpr std::uint16_t neg_mod(std::uint16_t value, std::uint16_t modulus) {
  return normalize(-static_cast<std::int64_t>(value), modulus);
}

inline constexpr std::uint16_t mul_mod(std::uint16_t lhs, std::uint16_t rhs, std::uint16_t modulus) {
  return normalize(static_cast<std::int64_t>(lhs) * static_cast<std::int64_t>(rhs), modulus);
}

// Multiply by a small signed integer (used for ternary ±1 scaling) and reduce.
inline constexpr std::uint16_t scale_mod(std::uint16_t value, int sign, std::uint16_t modulus) {
  return normalize(static_cast<std::int64_t>(value) * static_cast<std::int64_t>(sign), modulus);
}

inline constexpr std::int16_t center(std::uint16_t value, std::uint16_t modulus) {
  const std::uint16_t half = static_cast<std::uint16_t>(modulus / 2);
  if (value > half) {
    return static_cast<std::int16_t>(static_cast<int>(value) - static_cast<int>(modulus));
  }
  return static_cast<std::int16_t>(value);
}

inline constexpr bool fits_int64_product(std::uint16_t modulus, std::size_t terms) {
  const std::uint64_t bound =
      static_cast<std::uint64_t>(terms) * static_cast<std::uint64_t>(modulus - 1) *
      static_cast<std::uint64_t>(modulus - 1);
  return bound <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
}

}  // namespace smaug::math
