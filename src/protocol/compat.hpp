#pragma once

#include <cstdint>

namespace smaug::compat {

// Historical compatibility switches. The PDF is the starting point. Values that
// differ from the PDF are kept only when official KAT bytes require them.
// Official responses repeat every secret polynomial. The counter intended to
// separate those polynomials is written into an unused buffer, so one sample
// is stored k times. Ephemeral polynomials do use a one-byte nonce.
inline constexpr bool kReplicateSecret = true;
inline constexpr bool kReplicateEphemeral = false;
// Key generation accumulates e - A s. Encryption rounds A^T r.
inline constexpr bool kKeygenTranspose = false;
inline constexpr bool kEncryptTranspose = true;

enum class SeedExpand : std::uint8_t {
  // (rho, tau) = SHAKE128(seed), 32 bytes each. rho is stored in the public key.
  Shake128Split = 0,
  // The DRBG seed is stored as rho. tau = SHAKE128(seed).
  RawSeedRho = 1,
};

inline constexpr SeedExpand kSeedExpand = SeedExpand::Shake128Split;

enum class EncSeed : std::uint8_t {
  // First 32 bytes of SHA3-512(message || SHA3-256(pk)).
  Sha3512MessageThenPkHash = 0,
  // SHA3-256(message || SHA3-256(pk)).
  Sha3256MessageThenPkHash = 1,
  // First 32 bytes of SHA3-512(SHA3-256(pk) || message).
  Sha3512PkHashThenMessage = 2,
  // The encapsulation message itself.
  MessageBytes = 3,
  // SHAKE256(message || SHA3-256(pk), 32).
  Shake256MessageThenPkHash = 4,
};

inline constexpr EncSeed kEncSeed = EncSeed::Sha3512MessageThenPkHash;

enum class SharedSecretKdf : std::uint8_t {
  // SHAKE256(message || SHA3-256(ciphertext), 32).
  Shake256MessageThenCtHash = 0,
  // SHA3-256(message || SHA3-256(ciphertext)).
  Sha3256MessageThenCtHash = 1,
  // Second 32 bytes of SHA3-512(message || SHA3-256(pk)), Kyber-like, ignoring ct.
  Sha3512Hi = 2,
};

inline constexpr SharedSecretKdf kSharedSecret = SharedSecretKdf::Shake256MessageThenCtHash;

}  // namespace smaug::compat
