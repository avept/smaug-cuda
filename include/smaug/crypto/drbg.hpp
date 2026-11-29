#pragma once

#include "smaug/random.hpp"

#include <array>
#include <cstdint>
#include <span>

namespace smaug::crypto {

// AES-256 CTR DRBG used by the NIST PQC KAT harness.
// Entropy is 48 bytes, personalization is absent for official KATs, and each
// fill() call updates the state. Two shorter calls are not one longer call.
// This generator is never the default cryptographic randomness source.
class KatDrbg final : public RandomBytes {
 public:
  explicit KatDrbg(std::span<const std::uint8_t, 48> entropy);
  void fill(std::span<std::uint8_t> out) override;

 private:
  void update(const std::uint8_t* provided_48);
  void increment_v();
  std::array<std::uint8_t, 32> key_{};
  std::array<std::uint8_t, 16> v_{};
};

}  // namespace smaug::crypto
