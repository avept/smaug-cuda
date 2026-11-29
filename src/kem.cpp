#include "smaug/kem.hpp"

#include "protocol/compat.hpp"
#include "protocol/pke.hpp"

#include "smaug/crypto/hash.hpp"
#include "smaug/level.hpp"
#include "smaug/secure.hpp"

#include <cstring>
#include <limits>
#include <string>

namespace smaug {
namespace {

Result<KeyPair> from_status(Status status) { return Result<KeyPair>::failure(std::move(status)); }

std::array<std::uint8_t, 32> kdf(const std::array<std::uint8_t, 32>& left,
                                 const std::array<std::uint8_t, 32>& right, bool rejection) {
  std::array<std::uint8_t, 64> material{};
  std::memcpy(material.data(), left.data(), 32);
  std::memcpy(material.data() + 32, right.data(), 32);
  std::array<std::uint8_t, 32> out{};
  const auto mode = compat::kSharedSecret;
  if (mode == compat::SharedSecretKdf::Sha3256MessageThenCtHash) {
    out = crypto::sha3_256(material);
  } else if (mode == compat::SharedSecretKdf::Sha3512Hi && !rejection) {
    const auto digest = crypto::sha3_512(material);
    std::memcpy(out.data(), digest.data() + 32, 32);
  } else {
    crypto::shake256(material, out);
  }
  secure_clear(material.data(), material.size());
  return out;
}

SharedSecret select_secret(const std::array<std::uint8_t, 32>& accept,
                           const std::array<std::uint8_t, 32>& reject, std::uint8_t mask) {
  SharedSecret out;
  const auto inverted = static_cast<std::uint8_t>(~mask);
  for (std::size_t i = 0; i < 32; ++i) {
    out.bytes[i] = static_cast<std::uint8_t>((accept[i] & mask) | (reject[i] & inverted));
  }
  return out;
}

std::uint8_t equal_mask(std::span<const std::uint8_t> lhs, std::span<const std::uint8_t> rhs) {
  unsigned diff = static_cast<unsigned>(lhs.size() ^ rhs.size());
  const std::size_t n = lhs.size() < rhs.size() ? lhs.size() : rhs.size();
  for (std::size_t i = 0; i < n; ++i) {
    diff |= static_cast<unsigned>(lhs[i] ^ rhs[i]);
  }
  const std::uint32_t nonzero = (diff | (0u - diff)) >> 31;
  return static_cast<std::uint8_t>((nonzero ^ 1u) * 0xFFu);
}

bool batch_would_overflow(std::size_t count, std::size_t bytes_per_job) {
  if (count == 0) {
    return false;
  }
  if (bytes_per_job != 0 && count > std::numeric_limits<std::size_t>::max() / bytes_per_job) {
    return true;
  }
  constexpr std::size_t kMaxBytes = static_cast<std::size_t>(1) << 31;
  return count > kMaxBytes / (bytes_per_job == 0 ? 1 : bytes_per_job);
}

}  // namespace

Result<KeyPair> keygen_deterministic(Level level, Backend backend, const KemCoins& coins) {
  try {
    if (!backend_available(backend)) {
      return Result<KeyPair>::failure(Errc::BackendUnavailable, std::string(backend_name(backend)));
    }
    KeyPair keys;
    keys.public_key.level = level;
    keys.secret_key.level = level;
    std::vector<std::uint8_t> pke_secret;
    const Status status =
        pke_keygen(level, backend, std::span<const std::uint8_t, 32>(coins.seed.data(), 32),
                   keys.public_key.bytes, pke_secret);
    if (!status.ok()) {
      return from_status(status);
    }
    keys.secret_key.bytes = std::move(pke_secret);
    keys.secret_key.bytes.insert(keys.secret_key.bytes.end(), coins.rejection.begin(), coins.rejection.end());
    return Result<KeyPair>::success(std::move(keys));
  } catch (const CryptoFailure& failure) {
    return Result<KeyPair>::failure(Errc::CryptoFailure, failure.what());
  }
}

Result<KeyPair> keygen(Level level, Backend backend, RandomBytes& randomness) {
  KemCoins coins;
  try {
    randomness.fill(coins.seed);
    randomness.fill(coins.rejection);
  } catch (const CryptoFailure& failure) {
    return Result<KeyPair>::failure(Errc::CryptoFailure, failure.what());
  }
  return keygen_deterministic(level, backend, coins);
}

Result<Ciphertext> encrypt_deterministic(const PublicKey& public_key, const Message& message,
                                         Backend backend,
                                         const std::array<std::uint8_t, kMatrixSeedBytes>& seed) {
  try {
    Ciphertext ciphertext;
    const Status status =
        pke_encrypt(public_key, message, backend, std::span<const std::uint8_t, 32>(seed.data(), 32), ciphertext);
    if (!status.ok()) {
      return Result<Ciphertext>::failure(status);
    }
    return Result<Ciphertext>::success(std::move(ciphertext));
  } catch (const CryptoFailure& failure) {
    return Result<Ciphertext>::failure(Errc::CryptoFailure, failure.what());
  }
}

Result<Message> decrypt(const SecretKey& secret_key, const Ciphertext& ciphertext, Backend backend) {
  try {
    Message message;
    const Status status = pke_decrypt(secret_key, ciphertext, backend, message);
    if (!status.ok()) {
      return Result<Message>::failure(status);
    }
    return Result<Message>::success(message);
  } catch (const CryptoFailure& failure) {
    return Result<Message>::failure(Errc::CryptoFailure, failure.what());
  }
}

Result<Encapsulation> encapsulate_deterministic(const PublicKey& public_key, Backend backend,
                                                const EncapCoins& coins) {
  try {
    if (public_key.bytes.size() != parameters_for(public_key.level).public_key_bytes) {
      return Result<Encapsulation>::failure(Errc::MalformedInput, "public key length is not valid for its level");
    }
    const auto seed = derive_encryption_seed(coins.message, public_key.bytes);
    Ciphertext ciphertext;
    const Status status = pke_encrypt(public_key, coins.message, backend,
                                      std::span<const std::uint8_t, 32>(seed.data(), 32), ciphertext);
    if (!status.ok()) {
      return Result<Encapsulation>::failure(status);
    }
    const auto ct_hash = crypto::sha3_256(ciphertext.bytes);
    Encapsulation out;
    out.ciphertext = std::move(ciphertext);
    out.shared_secret.bytes = kdf(coins.message.bytes, ct_hash, false);
    return Result<Encapsulation>::success(std::move(out));
  } catch (const CryptoFailure& failure) {
    return Result<Encapsulation>::failure(Errc::CryptoFailure, failure.what());
  }
}

Result<Encapsulation> encapsulate(const PublicKey& public_key, Backend backend, RandomBytes& randomness) {
  EncapCoins coins;
  try {
    randomness.fill(coins.message.bytes);
  } catch (const CryptoFailure& failure) {
    return Result<Encapsulation>::failure(Errc::CryptoFailure, failure.what());
  }
  return encapsulate_deterministic(public_key, backend, coins);
}

Result<SharedSecret> decapsulate(const SecretKey& secret_key, const PublicKey& public_key,
                                 const Ciphertext& ciphertext, Backend backend) {
  try {
    const Parameters params = parameters_for(public_key.level);
    if (secret_key.level != public_key.level || ciphertext.level != public_key.level) {
      return Result<SharedSecret>::failure(Errc::InvalidArgument, "parameter sets do not match");
    }
    if (public_key.bytes.size() != params.public_key_bytes || secret_key.bytes.size() != params.kem_secret_bytes ||
        ciphertext.bytes.size() != params.ciphertext_bytes) {
      return Result<SharedSecret>::failure(Errc::MalformedInput,
                                           "key or ciphertext length does not match the parameter set");
    }
    Message recovered;
    const Status dec_status = pke_decrypt(secret_key, ciphertext, backend, recovered);
    if (!dec_status.ok()) {
      return Result<SharedSecret>::failure(dec_status);
    }
    const auto seed = derive_encryption_seed(recovered, public_key.bytes);
    Ciphertext recomputed;
    const Status enc_status = pke_encrypt(public_key, recovered, backend,
                                          std::span<const std::uint8_t, 32>(seed.data(), 32), recomputed);
    if (!enc_status.ok()) {
      return Result<SharedSecret>::failure(enc_status);
    }
    const auto ct_hash = crypto::sha3_256(ciphertext.bytes);
    std::array<std::uint8_t, 32> rejection{};
    std::memcpy(rejection.data(), secret_key.bytes.data() + params.pke_secret_bytes, 32);
    const auto accept = kdf(recovered.bytes, ct_hash, false);
    const auto reject = kdf(rejection, ct_hash, true);
    const std::uint8_t mask = equal_mask(ciphertext.bytes, recomputed.bytes);
    SharedSecret secret = select_secret(accept, reject, mask);
    secure_clear(rejection.data(), rejection.size());
    secure_clear(recovered.bytes.data(), recovered.bytes.size());
    return Result<SharedSecret>::success(secret);
  } catch (const CryptoFailure& failure) {
    return Result<SharedSecret>::failure(Errc::CryptoFailure, failure.what());
  }
}

Result<std::vector<KeyPair>> keygen_batch(Level level, Backend backend, std::size_t count,
                                          RandomBytes& randomness) {
  if (count == 0) {
    return Result<std::vector<KeyPair>>::success({});
  }
  const Parameters params = parameters_for(level);
  if (batch_would_overflow(count, params.public_key_bytes + params.kem_secret_bytes)) {
    return Result<std::vector<KeyPair>>::failure(Errc::AllocationFailure, "batch size overflows");
  }
  if (!backend_available(backend)) {
    return Result<std::vector<KeyPair>>::failure(Errc::BackendUnavailable, std::string(backend_name(backend)));
  }
  std::vector<KemCoins> coins(count);
  try {
    for (std::size_t i = 0; i < count; ++i) {
      randomness.fill(coins[i].seed);
      randomness.fill(coins[i].rejection);
    }
  } catch (const CryptoFailure& failure) {
    return Result<std::vector<KeyPair>>::failure(Errc::CryptoFailure, failure.what());
  }
  std::vector<KeyPair> keys;
  keys.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    auto key = keygen_deterministic(level, backend, coins[i]);
    secure_clear(coins[i].seed.data(), coins[i].seed.size());
    secure_clear(coins[i].rejection.data(), coins[i].rejection.size());
    if (!key.ok()) {
      return Result<std::vector<KeyPair>>::failure(key.status());
    }
    keys.push_back(std::move(key.value()));
  }
  return Result<std::vector<KeyPair>>::success(std::move(keys));
}

Result<std::vector<Encapsulation>> encapsulate_batch(const std::vector<PublicKey>& public_keys, Backend backend,
                                                     RandomBytes& randomness) {
  if (public_keys.empty()) {
    return Result<std::vector<Encapsulation>>::success({});
  }
  if (!backend_available(backend)) {
    return Result<std::vector<Encapsulation>>::failure(Errc::BackendUnavailable,
                                                       std::string(backend_name(backend)));
  }
  std::vector<EncapCoins> coins(public_keys.size());
  try {
    for (std::size_t i = 0; i < coins.size(); ++i) {
      randomness.fill(coins[i].message.bytes);
    }
  } catch (const CryptoFailure& failure) {
    return Result<std::vector<Encapsulation>>::failure(Errc::CryptoFailure, failure.what());
  }
  std::vector<Encapsulation> out;
  out.reserve(public_keys.size());
  for (std::size_t i = 0; i < public_keys.size(); ++i) {
    auto enc = encapsulate_deterministic(public_keys[i], backend, coins[i]);
    secure_clear(coins[i].message.bytes.data(), coins[i].message.bytes.size());
    if (!enc.ok()) {
      return Result<std::vector<Encapsulation>>::failure(enc.status());
    }
    out.push_back(std::move(enc.value()));
  }
  return Result<std::vector<Encapsulation>>::success(std::move(out));
}

Result<std::vector<SharedSecret>> decapsulate_batch(const std::vector<SecretKey>& secret_keys,
                                                    const std::vector<PublicKey>& public_keys,
                                                    const std::vector<Ciphertext>& ciphertexts, Backend backend) {
  if (secret_keys.empty() && public_keys.empty() && ciphertexts.empty()) {
    return Result<std::vector<SharedSecret>>::success({});
  }
  if (secret_keys.size() != public_keys.size() || public_keys.size() != ciphertexts.size()) {
    return Result<std::vector<SharedSecret>>::failure(Errc::InvalidArgument, "batch lengths differ");
  }
  std::vector<SharedSecret> out;
  out.reserve(secret_keys.size());
  for (std::size_t i = 0; i < secret_keys.size(); ++i) {
    auto secret = decapsulate(secret_keys[i], public_keys[i], ciphertexts[i], backend);
    if (!secret.ok()) {
      return Result<std::vector<SharedSecret>>::failure(secret.status());
    }
    out.push_back(std::move(secret.value()));
  }
  return Result<std::vector<SharedSecret>>::success(std::move(out));
}

Result<bool> self_test(Level level, Backend backend) {
  SecureRandom randomness;
  auto keys = keygen(level, backend, randomness);
  if (!keys.ok()) {
    return Result<bool>::failure(keys.status());
  }
  auto enc = encapsulate(keys.value().public_key, backend, randomness);
  if (!enc.ok()) {
    return Result<bool>::failure(enc.status());
  }
  auto dec = decapsulate(keys.value().secret_key, keys.value().public_key, enc.value().ciphertext, backend);
  if (!dec.ok()) {
    return Result<bool>::failure(dec.status());
  }
  return Result<bool>::success(dec.value() == enc.value().shared_secret);
}

}  // namespace smaug
