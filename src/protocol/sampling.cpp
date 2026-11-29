#include "protocol/sampling.hpp"

#include "smaug/crypto/hash.hpp"
#include "smaug/error.hpp"
#include "smaug/math/mod.hpp"
#include "smaug/math/packing.hpp"
#include "smaug/secure.hpp"

#include <array>
#include <cstring>

namespace smaug {
namespace {

constexpr std::size_t kHistoricalWordBytes = 8;

std::uint64_t load_le64(const std::uint8_t* bytes) {
  std::uint64_t word = 0;
  for (int i = 0; i < 8; ++i) {
    word |= static_cast<std::uint64_t>(bytes[i]) << (8 * i);
  }
  return word;
}

void store_le64(std::uint8_t* bytes, std::uint64_t word) {
  for (int i = 0; i < 8; ++i) {
    bytes[i] = static_cast<std::uint8_t>(word >> (8 * i));
  }
}

// Fixed-weight ternary sampler. Each 64-bit word yields six 10-bit trials.
// A 32-byte SHAKE256 block is refreshed by hashing itself when it is exhausted.
SparsePoly sample_hwt_shake256(std::span<const std::uint8_t> seed, std::size_t weight) {
  if (weight == 0 || weight > SparsePoly::kMaxWeight) {
    throw CryptoFailure("Hamming weight is outside the supported range");
  }
  std::array<std::uint8_t, 32> block{};
  crypto::shake256(seed, block);

  std::array<std::int8_t, kDegree> coeffs{};
  std::size_t filled = 0;
  std::size_t word_index = 0;
  std::size_t refreshes = 0;
  while (filled < weight) {
    if (word_index == block.size() / kHistoricalWordBytes) {
      if (++refreshes > 64) {
        throw CryptoFailure("HWT did not reach the requested weight");
      }
      std::array<std::uint8_t, 32> next{};
      crypto::shake256(block, next);
      block = next;
      word_index = 0;
    }
    const std::uint64_t word = load_le64(block.data() + word_index * kHistoricalWordBytes);
    ++word_index;
    for (int slot = 0; slot < 6 && filled < weight; ++slot) {
      const unsigned shift = static_cast<unsigned>(10 * slot);
      const auto degree = static_cast<std::uint8_t>(word >> shift);
      if (coeffs[degree] != 0) {
        continue;
      }
      const auto sign_bits = static_cast<std::uint8_t>(word >> (shift + 8));
      const int sign = (sign_bits & 0x02) - 1;
      coeffs[degree] = static_cast<std::int8_t>(sign);
      ++filled;
    }
  }

  SparsePoly sparse;
  if (!sparse_from_signed(coeffs, weight, sparse)) {
    throw CryptoFailure("HWT produced an inconsistent sparse polynomial");
  }
  secure_clear(block.data(), block.size());
  return sparse;
}

// Constant-time D1 circuit: 10 random bits per coefficient, magnitude in {0,1,2,3}.
// The bit predicates are the minimized cumulative table for sigma = 1.0625.
int d1_centered(const std::uint64_t lane[10], unsigned bit) {
  const std::uint64_t x0 = lane[0];
  const std::uint64_t x1 = lane[1];
  const std::uint64_t x2 = lane[2];
  const std::uint64_t x3 = lane[3];
  const std::uint64_t x4 = lane[4];
  const std::uint64_t x5 = lane[5];
  const std::uint64_t x6 = lane[6];
  const std::uint64_t x7 = lane[7];
  const std::uint64_t x8 = lane[8];
  const std::uint64_t x9 = lane[9];
  const std::uint64_t low =
      (x0 & x1 & x2 & x3 & x4 & x5 & x7 & ~x8) | (x0 & x3 & x4 & x5 & x6 & x8) |
      (x1 & x3 & x4 & x5 & x6 & x8) | (x2 & x3 & x4 & x5 & x6 & x8) | (~x2 & ~x3 & ~x6 & x8) |
      (~x1 & ~x3 & ~x6 & x8) | (x6 & x7 & ~x8) | (~x5 & ~x6 & x8) | (~x4 & ~x6 & x8) | (~x7 & x8);
  const std::uint64_t high =
      (x1 & x2 & x4 & x5 & x7 & x8) | (x3 & x4 & x5 & x7 & x8) | (x6 & x7 & x8);
  const unsigned magnitude =
      static_cast<unsigned>(((low >> bit) & 1u) | (((high >> bit) & 1u) << 1));
  const unsigned sign = static_cast<unsigned>((x9 >> bit) & 1u);
  if (sign == 0 || magnitude == 0) {
    return static_cast<int>(magnitude);
  }
  return -static_cast<int>(magnitude);
}

PolyQ sample_d1_poly(std::span<const std::uint8_t> seed) {
  constexpr std::size_t kWords = 10 * kDegree / 64;
  constexpr std::size_t kBytes = kWords * kHistoricalWordBytes;
  std::array<std::uint8_t, kBytes> stream{};
  crypto::shake128(seed, stream);
  std::array<std::uint64_t, kWords> words{};
  for (std::size_t i = 0; i < kWords; ++i) {
    words[i] = load_le64(stream.data() + i * kHistoricalWordBytes);
  }
  PolyQ poly;
  std::size_t cursor = 0;
  for (std::size_t block = 0; block < kDegree / 64; ++block) {
    const std::uint64_t* lane = words.data() + cursor;
    for (unsigned bit = 0; bit < 64; ++bit) {
      poly.coeffs[block * 64 + bit] = math::normalize(d1_centered(lane, bit), kModulusQ);
    }
    cursor += 10;
  }
  secure_clear(stream.data(), stream.size());
  return poly;
}

}  // namespace

std::array<std::uint8_t, 64> expand_master_seed(std::span<const std::uint8_t, 32> seed) {
  std::array<std::uint8_t, 64> expanded{};
  crypto::shake128(seed, expanded);
  return expanded;
}

std::array<std::uint8_t, 32> derive_matrix_seed(const std::array<std::uint8_t, 64>& master) {
  std::array<std::uint8_t, 32> rho{};
  crypto::shake128(std::span<const std::uint8_t>(master.data() + 32, 32), rho);
  return rho;
}

SparsePoly sample_hwt(std::span<const std::uint8_t> seed, std::size_t weight) {
  return sample_hwt_shake256(seed, weight);
}

SparsePoly sample_secret_polynomial(const std::array<std::uint8_t, 64>& master, std::size_t weight) {
  // The historical sampler reads 32 + 8 bytes and ignores the per-component counter
  // it writes into a different buffer, so every secret polynomial is identical.
  constexpr std::size_t kSecretInput = 32 + kHistoricalWordBytes;
  std::array<std::uint8_t, 32> squeezed{};
  crypto::shake128(std::span<const std::uint8_t>(master.data(), kSecretInput), squeezed);
  SparsePoly secret = sample_hwt_shake256(squeezed, weight);
  secure_clear(squeezed.data(), squeezed.size());
  return secret;
}

std::vector<PolyQ> sample_noise_vector(const std::array<std::uint8_t, 64>& master, std::size_t rank) {
  std::vector<PolyQ> noise(rank);
  for (std::size_t index = 0; index < rank; ++index) {
    std::array<std::uint8_t, 32 + kHistoricalWordBytes> seed{};
    std::memcpy(seed.data(), master.data(), 32);
    const std::uint64_t nonce = static_cast<std::uint64_t>(rank) * static_cast<std::uint64_t>(index);
    store_le64(seed.data() + 32, nonce);
    noise[index] = sample_d1_poly(seed);
    secure_clear(seed.data(), seed.size());
  }
  return noise;
}

std::vector<SparsePoly> sample_ephemeral_vector(std::span<const std::uint8_t, 32> delta,
                                               std::span<const std::uint8_t> public_key, std::size_t rank,
                                               std::size_t weight) {
  const auto pk_hash = crypto::sha3_256(public_key);
  std::array<std::uint8_t, 65> input{};
  std::memcpy(input.data(), delta.data(), 32);
  std::memcpy(input.data() + 32, pk_hash.data(), 32);
  std::vector<SparsePoly> ephemeral(rank);
  for (std::size_t index = 0; index < rank; ++index) {
    input[64] = static_cast<std::uint8_t>(index);
    ephemeral[index] = sample_hwt_shake256(input, weight);
  }
  secure_clear(input.data(), input.size());
  return ephemeral;
}

std::vector<PolyQ> sample_d1(std::span<const std::uint8_t> seed, std::size_t polynomials) {
  std::vector<PolyQ> out(polynomials);
  for (std::size_t i = 0; i < polynomials; ++i) {
    out[i] = sample_d1_poly(seed);
  }
  return out;
}

std::vector<PolyQ> expand_a(std::span<const std::uint8_t> rho, std::size_t rank) {
  const std::size_t bytes = rank * rank * kRqBytes;
  std::vector<std::uint8_t> stream(bytes);
  crypto::shake128(rho, stream);
  std::vector<PolyQ> matrix(rank * rank);
  for (std::size_t index = 0; index < matrix.size(); ++index) {
    matrix[index] =
        unpack_rq(std::span<const std::uint8_t>(stream.data() + index * kRqBytes, kRqBytes));
  }
  secure_clear(stream);
  return matrix;
}

}  // namespace smaug
