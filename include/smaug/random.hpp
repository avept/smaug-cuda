#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace smaug {

// Byte source used by key generation and encapsulation.
// SecureRandom is the ordinary cryptographic source. Deterministic sources live
// in deterministic.hpp and are for KATs, tests, and controlled benchmarks.
class RandomBytes {
 public:
  virtual ~RandomBytes() = default;
  virtual void fill(std::span<std::uint8_t> out) = 0;
};

class SecureRandom final : public RandomBytes {
 public:
  void fill(std::span<std::uint8_t> out) override;
};

}  // namespace smaug
