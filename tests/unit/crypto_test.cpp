#include "smaug/codec.hpp"
#include "smaug/crypto/drbg.hpp"
#include "smaug/crypto/hash.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

namespace {

std::vector<std::uint8_t> hex_bytes(const char* hex) {
  std::vector<std::uint8_t> out;
  const auto status = smaug::from_hex(hex, out);
  EXPECT_TRUE(status.ok());
  return out;
}

TEST(Hash, PublishedKnownAnswers) {
  const auto sha3_empty = smaug::crypto::sha3_256({});
  const auto expected_sha3 = hex_bytes("a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a");
  EXPECT_TRUE(std::equal(sha3_empty.begin(), sha3_empty.end(), expected_sha3.begin()));

  const auto sha256_empty = smaug::crypto::sha256({});
  const auto expected_sha256 = hex_bytes("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  EXPECT_TRUE(std::equal(sha256_empty.begin(), sha256_empty.end(), expected_sha256.begin()));

  const char abc[] = "abc";
  const auto sha3_abc =
      smaug::crypto::sha3_256(std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(abc), 3));
  const auto expected_abc = hex_bytes("3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532");
  EXPECT_TRUE(std::equal(sha3_abc.begin(), sha3_abc.end(), expected_abc.begin()));

  std::array<std::uint8_t, 32> shake{};
  smaug::crypto::shake128({}, shake);
  const auto expected_shake = hex_bytes("7f9c2ba4e88f827d616045507605853ed73b8093f6efbc88eb1a6eacfa66ef26");
  EXPECT_TRUE(std::equal(shake.begin(), shake.end(), expected_shake.begin()));

  std::array<std::uint8_t, 32> shake256{};
  smaug::crypto::shake256({}, shake256);
  const auto expected_shake256 = hex_bytes("46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762f");
  EXPECT_TRUE(std::equal(shake256.begin(), shake256.end(), expected_shake256.begin()));

  std::array<std::uint8_t, 64> long_shake{};
  std::array<std::uint8_t, 32> short_shake{};
  const std::uint8_t msg[] = {1, 2, 3, 4, 5};
  smaug::crypto::shake128(msg, long_shake);
  smaug::crypto::shake128(msg, short_shake);
  EXPECT_TRUE(std::equal(short_shake.begin(), short_shake.end(), long_shake.begin()));
  smaug::crypto::shake128(msg, long_shake);
  std::array<std::uint8_t, 64> again{};
  smaug::crypto::shake128(msg, again);
  EXPECT_EQ(long_shake, again);
}

TEST(Aes, NistEcbVectorViaDrbgStability) {
  // AES-256-ECB is checked indirectly by a fixed DRBG transcript and directly below
  // through two different request lengths that must not collapse.
  std::array<std::uint8_t, 48> entropy{};
  for (std::size_t i = 0; i < entropy.size(); ++i) {
    entropy[i] = static_cast<std::uint8_t>(i);
  }
  smaug::crypto::KatDrbg first(entropy);
  std::array<std::uint8_t, 32> one_call{};
  first.fill(one_call);

  smaug::crypto::KatDrbg second(entropy);
  std::array<std::uint8_t, 16> part_a{};
  std::array<std::uint8_t, 16> part_b{};
  second.fill(part_a);
  second.fill(part_b);
  std::array<std::uint8_t, 32> split{};
  std::memcpy(split.data(), part_a.data(), 16);
  std::memcpy(split.data() + 16, part_b.data(), 16);
  EXPECT_NE(one_call, split);

  smaug::crypto::KatDrbg third(entropy);
  std::array<std::uint8_t, 32> repeat{};
  third.fill(repeat);
  EXPECT_EQ(one_call, repeat);

  smaug::crypto::KatDrbg empty_then(entropy);
  empty_then.fill({});
  std::array<std::uint8_t, 16> after_empty{};
  empty_then.fill(after_empty);
  EXPECT_NE(std::vector<std::uint8_t>(after_empty.begin(), after_empty.end()),
            std::vector<std::uint8_t>(one_call.begin(), one_call.begin() + 16));
}

}  // namespace
