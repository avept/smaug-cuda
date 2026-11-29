#pragma once

#include "smaug/level.hpp"
#include "smaug/math/poly.hpp"

#include <cstdint>

namespace smaug {

// round(x / 4) for x in Z_1024, half-up, then reduced into Z_256.
// 1022 and 1023 round to 256, whose canonical residue modulo 256 is 0.
inline constexpr std::uint16_t round_q_to_p_coeff(std::uint16_t coefficient) {
  return static_cast<std::uint16_t>(((static_cast<std::uint32_t>(coefficient) + 2u) >> 2) & 0xFFu);
}

// round(y / 128) for y in Z_256, half-up, then reduced into Z_2.
// 255 rounds to 2, whose canonical residue modulo 2 is 0.
inline constexpr std::uint16_t round_p_to_t_coeff(std::uint16_t coefficient) {
  return static_cast<std::uint16_t>(((static_cast<std::uint32_t>(coefficient) + 64u) >> 7) & 0x1u);
}

inline PolyP round_q_to_p(const PolyQ& poly) {
  PolyP out;
  for (std::size_t i = 0; i < kDegree; ++i) {
    out.coeffs[i] = round_q_to_p_coeff(poly.coeffs[i]);
  }
  return out;
}

inline PolyT round_p_to_t(const PolyP& poly) {
  PolyT out;
  for (std::size_t i = 0; i < kDegree; ++i) {
    out.coeffs[i] = round_p_to_t_coeff(poly.coeffs[i]);
  }
  return out;
}

// Message bit i is bit (i % 8) of byte (i / 8), least significant bit first.
// The bit is embedded as (q/t) * bit = 512 * bit in Z_q before scaling to Z_p.
inline PolyQ message_to_rq(const std::uint8_t message[kMessageBytes]) {
  PolyQ poly;
  for (std::size_t i = 0; i < kDegree; ++i) {
    const unsigned bit =
        (static_cast<unsigned>(message[i / 8]) >> static_cast<unsigned>(i % 8)) & 1u;
    poly.coeffs[i] = static_cast<std::uint16_t>(bit * (kModulusQ / kModulusT));
  }
  return poly;
}

inline void poly_t_to_message(const PolyT& poly, std::uint8_t message[kMessageBytes]) {
  for (std::size_t i = 0; i < kMessageBytes; ++i) {
    message[i] = 0;
  }
  for (std::size_t i = 0; i < kDegree; ++i) {
    if (poly.coeffs[i] & 1u) {
      message[i / 8] = static_cast<std::uint8_t>(message[i / 8] | (1u << (i % 8)));
    }
  }
}

}  // namespace smaug
