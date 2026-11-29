#pragma once

#include "smaug/backend.hpp"
#include "smaug/error.hpp"
#include "smaug/keys.hpp"
#include "smaug/random.hpp"

#include <cstddef>
#include <vector>

namespace smaug {

// Ordinary operations draw from the supplied randomness source.
// SecureRandom is the cryptographic default. A deterministic source must be
// supplied explicitly by the caller.
Result<KeyPair> keygen(Level level, Backend backend, RandomBytes& randomness);
Result<Encapsulation> encapsulate(const PublicKey& public_key, Backend backend,
                                  RandomBytes& randomness);
Result<SharedSecret> decapsulate(const SecretKey& secret_key, const PublicKey& public_key,
                                 const Ciphertext& ciphertext, Backend backend);

// Deterministic interfaces. Coins are the raw random draws, not derived seeds.
struct KemCoins {
  std::array<std::uint8_t, kMatrixSeedBytes> seed{};
  std::array<std::uint8_t, kRejectionBytes> rejection{};
};

struct EncapCoins {
  Message message;
};

Result<KeyPair> keygen_deterministic(Level level, Backend backend, const KemCoins& coins);
Result<Encapsulation> encapsulate_deterministic(const PublicKey& public_key, Backend backend,
                                                const EncapCoins& coins);

// The PKE encryption seed is the historical input of deterministic encryption.
// This is the interface used by encapsulation; it is not a randomized CPA API.
Result<Ciphertext> encrypt_deterministic(const PublicKey& public_key, const Message& message,
                                         Backend backend,
                                         const std::array<std::uint8_t, kMatrixSeedBytes>& seed);
Result<Message> decrypt(const SecretKey& secret_key, const Ciphertext& ciphertext, Backend backend);

// Batch operations pre-draw randomness in index order, then evaluate jobs.
// An empty batch succeeds and does not allocate cryptographic state.
Result<std::vector<KeyPair>> keygen_batch(Level level, Backend backend, std::size_t count,
                                          RandomBytes& randomness);
Result<std::vector<Encapsulation>> encapsulate_batch(const std::vector<PublicKey>& public_keys,
                                                     Backend backend, RandomBytes& randomness);
Result<std::vector<SharedSecret>> decapsulate_batch(const std::vector<SecretKey>& secret_keys,
                                                    const std::vector<PublicKey>& public_keys,
                                                    const std::vector<Ciphertext>& ciphertexts,
                                                    Backend backend);

Result<bool> self_test(Level level, Backend backend);

}  // namespace smaug
