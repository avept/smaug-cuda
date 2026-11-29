#pragma once

#include "smaug/kem.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace smaug {

Status pke_keygen(Level level, Backend backend, std::span<const std::uint8_t, 32> seed,
                  std::vector<std::uint8_t>& public_key, std::vector<std::uint8_t>& secret_key);

Status pke_encrypt(const PublicKey& public_key, const Message& message, Backend backend,
                   std::span<const std::uint8_t, 32> seed, Ciphertext& ciphertext);

Status pke_decrypt(const SecretKey& secret_key, const Ciphertext& ciphertext, Backend backend,
                   Message& message);

std::array<std::uint8_t, 32> derive_encryption_seed(const Message& message,
                                                   std::span<const std::uint8_t> public_key);

}  // namespace smaug
