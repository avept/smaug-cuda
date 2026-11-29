#pragma once

#include "smaug/level.hpp"
#include "smaug/secure.hpp"

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

namespace smaug {

struct PublicKey {
  Level level = Level::Smaug128;
  std::vector<std::uint8_t> bytes;
};

struct SecretKey {
  Level level = Level::Smaug128;
  std::vector<std::uint8_t> bytes;

  SecretKey() = default;
  SecretKey(const SecretKey&) = default;
  SecretKey& operator=(const SecretKey& other) = default;
  SecretKey(SecretKey&& other) noexcept : level(other.level), bytes(std::move(other.bytes)) {}
  SecretKey& operator=(SecretKey&& other) noexcept {
    if (this != &other) {
      secure_clear(bytes);
      level = other.level;
      bytes = std::move(other.bytes);
    }
    return *this;
  }
  ~SecretKey() { secure_clear(bytes); }
};

struct Ciphertext {
  Level level = Level::Smaug128;
  std::vector<std::uint8_t> bytes;
};

struct SharedSecret {
  std::array<std::uint8_t, kSharedSecretBytes> bytes{};

  SharedSecret() = default;
  SharedSecret(const SharedSecret&) = default;
  SharedSecret& operator=(const SharedSecret&) = default;
  SharedSecret(SharedSecret&& other) noexcept : bytes(other.bytes) { secure_clear(other.bytes); }
  SharedSecret& operator=(SharedSecret&& other) noexcept {
    if (this != &other) {
      secure_clear(bytes);
      bytes = other.bytes;
      secure_clear(other.bytes);
    }
    return *this;
  }
  ~SharedSecret() { secure_clear(bytes); }
};

struct Message {
  std::array<std::uint8_t, kMessageBytes> bytes{};
};

struct KeyPair {
  PublicKey public_key;
  SecretKey secret_key;
};

struct Encapsulation {
  Ciphertext ciphertext;
  SharedSecret shared_secret;
};

inline bool operator==(const SharedSecret& lhs, const SharedSecret& rhs) {
  unsigned diff = 0;
  for (std::size_t i = 0; i < kSharedSecretBytes; ++i) {
    diff |= static_cast<unsigned>(lhs.bytes[i] ^ rhs.bytes[i]);
  }
  return diff == 0;
}

}  // namespace smaug
