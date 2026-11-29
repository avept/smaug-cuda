#include "smaug/kem.hpp"
#include "smaug/random.hpp"

#include <gtest/gtest.h>

namespace {

class SeededRandom final : public smaug::RandomBytes {
 public:
  explicit SeededRandom(std::uint8_t start) : next_(start) {}
  void fill(std::span<std::uint8_t> out) override {
    for (auto& byte : out) {
      byte = next_++;
    }
  }

 private:
  std::uint8_t next_;
};

TEST(KemIntegration, RoundTripAllLevels) {
  const smaug::Level levels[] = {smaug::Level::Smaug128, smaug::Level::Smaug192, smaug::Level::Smaug256};
  const smaug::Message patterns[] = {
      {},
      [] {
        smaug::Message message;
        message.bytes.fill(0xFF);
        return message;
      }(),
      [] {
        smaug::Message message;
        for (std::size_t i = 0; i < message.bytes.size(); ++i) {
          message.bytes[i] = static_cast<std::uint8_t>(i % 2 == 0 ? 0xAA : 0x55);
        }
        return message;
      }(),
  };
  for (smaug::Level level : levels) {
    for (smaug::Backend backend : {smaug::Backend::CpuDense, smaug::Backend::CpuSparse}) {
      smaug::KemCoins coins;
      for (std::size_t i = 0; i < coins.seed.size(); ++i) {
        coins.seed[i] = static_cast<std::uint8_t>(i + 1);
        coins.rejection[i] = static_cast<std::uint8_t>(0xA0 + i);
      }
      auto keys = smaug::keygen_deterministic(level, backend, coins);
      ASSERT_TRUE(keys.ok()) << keys.status().detail;
      const auto params = smaug::parameters_for(level);
      EXPECT_EQ(keys.value().public_key.bytes.size(), params.public_key_bytes);
      EXPECT_EQ(keys.value().secret_key.bytes.size(), params.kem_secret_bytes);
      for (const smaug::Message& message : patterns) {
        const auto seed = coins.seed;
        auto ct = smaug::encrypt_deterministic(keys.value().public_key, message, backend, seed);
        ASSERT_TRUE(ct.ok()) << ct.status().detail;
        EXPECT_EQ(ct.value().bytes.size(), params.ciphertext_bytes);
        auto recovered = smaug::decrypt(keys.value().secret_key, ct.value(), backend);
        ASSERT_TRUE(recovered.ok()) << recovered.status().detail;
        EXPECT_EQ(recovered.value().bytes, message.bytes) << smaug::level_name(level);
      }
      smaug::EncapCoins encap;
      encap.message.bytes.fill(0x3C);
      auto enc = smaug::encapsulate_deterministic(keys.value().public_key, backend, encap);
      ASSERT_TRUE(enc.ok());
      auto dec = smaug::decapsulate(keys.value().secret_key, keys.value().public_key, enc.value().ciphertext, backend);
      ASSERT_TRUE(dec.ok());
      EXPECT_EQ(dec.value().bytes, enc.value().shared_secret.bytes);
    }
  }
}

TEST(KemIntegration, SecureRandomAndRejection) {
  smaug::SecureRandom randomness;
  auto keys = smaug::keygen(smaug::Level::Smaug128, smaug::Backend::CpuSparse, randomness);
  ASSERT_TRUE(keys.ok());
  auto enc = smaug::encapsulate(keys.value().public_key, smaug::Backend::CpuSparse, randomness);
  ASSERT_TRUE(enc.ok());
  auto dec = smaug::decapsulate(keys.value().secret_key, keys.value().public_key, enc.value().ciphertext,
                                smaug::Backend::CpuDense);
  ASSERT_TRUE(dec.ok());
  EXPECT_EQ(dec.value().bytes, enc.value().shared_secret.bytes);

  auto tampered = enc.value().ciphertext;
  tampered.bytes[0] ^= 0x01;
  auto rejected = smaug::decapsulate(keys.value().secret_key, keys.value().public_key, tampered,
                                     smaug::Backend::CpuSparse);
  ASSERT_TRUE(rejected.ok());
  EXPECT_NE(rejected.value().bytes, enc.value().shared_secret.bytes);
  auto rejected_again = smaug::decapsulate(keys.value().secret_key, keys.value().public_key, tampered,
                                           smaug::Backend::CpuSparse);
  ASSERT_TRUE(rejected_again.ok());
  EXPECT_EQ(rejected.value().bytes, rejected_again.value().bytes);
}

}  // namespace
