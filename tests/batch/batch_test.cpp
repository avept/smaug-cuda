#include "smaug/kem.hpp"

#include <gtest/gtest.h>

namespace {

class CounterRandom final : public smaug::RandomBytes {
 public:
  void fill(std::span<std::uint8_t> out) override {
    for (auto& byte : out) {
      byte = static_cast<std::uint8_t>(counter_++);
    }
  }
  void reset() { counter_ = 0; }

 private:
  unsigned counter_ = 0;
};

TEST(Batch, EmptyAndScalarEquivalence) {
  CounterRandom randomness;
  auto empty = smaug::keygen_batch(smaug::Level::Smaug128, smaug::Backend::CpuSparse, 0, randomness);
  ASSERT_TRUE(empty.ok());
  EXPECT_TRUE(empty.value().empty());

  randomness.reset();
  auto batched = smaug::keygen_batch(smaug::Level::Smaug192, smaug::Backend::CpuDense, 3, randomness);
  ASSERT_TRUE(batched.ok());
  ASSERT_EQ(batched.value().size(), 3u);

  randomness.reset();
  for (int i = 0; i < 3; ++i) {
    auto scalar = smaug::keygen(smaug::Level::Smaug192, smaug::Backend::CpuSparse, randomness);
    ASSERT_TRUE(scalar.ok());
    EXPECT_EQ(scalar.value().public_key.bytes, batched.value()[static_cast<std::size_t>(i)].public_key.bytes);
    EXPECT_EQ(scalar.value().secret_key.bytes, batched.value()[static_cast<std::size_t>(i)].secret_key.bytes);
  }
}

TEST(Batch, OddSizesAndDecapsulation) {
  const std::size_t sizes[] = {0, 3, 7, 31, 33};
  for (std::size_t size : sizes) {
    CounterRandom randomness;
    auto keys = smaug::keygen_batch(smaug::Level::Smaug128, smaug::Backend::CpuSparse, size, randomness);
    ASSERT_TRUE(keys.ok());
    std::vector<smaug::PublicKey> public_keys;
    for (const auto& key : keys.value()) {
      public_keys.push_back(key.public_key);
    }
    CounterRandom encap_random;
    auto enc = smaug::encapsulate_batch(public_keys, smaug::Backend::CpuDense, encap_random);
    ASSERT_TRUE(enc.ok());
    EXPECT_EQ(enc.value().size(), size);
    if (size == 0) {
      continue;
    }
    std::vector<smaug::SecretKey> secrets;
    std::vector<smaug::Ciphertext> cts;
    for (std::size_t i = 0; i < size; ++i) {
      secrets.push_back(keys.value()[i].secret_key);
      cts.push_back(enc.value()[i].ciphertext);
    }
    auto dec = smaug::decapsulate_batch(secrets, public_keys, cts, smaug::Backend::CpuSparse);
    ASSERT_TRUE(dec.ok());
    for (std::size_t i = 0; i < size; ++i) {
      EXPECT_EQ(dec.value()[i].bytes, enc.value()[i].shared_secret.bytes);
    }
  }
}

}  // namespace
