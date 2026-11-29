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

// Every job uses the same parameter set. Mathematical products are evaluated in chunks.
Status pke_keygen_batch(Level level, Backend backend, const std::vector<std::array<std::uint8_t, 32>>& seeds,
                        std::vector<std::vector<std::uint8_t>>& public_keys,
                        std::vector<std::vector<std::uint8_t>>& secret_keys);

Status pke_encrypt_batch(const std::vector<PublicKey>& public_keys, const std::vector<Message>& messages,
                         Backend backend, const std::vector<std::array<std::uint8_t, 32>>& seeds,
                         std::vector<Ciphertext>& ciphertexts);

Status pke_decrypt_batch(const std::vector<SecretKey>& secret_keys, const std::vector<Ciphertext>& ciphertexts,
                         Backend backend, std::vector<Message>& messages);

}  // namespace smaug
