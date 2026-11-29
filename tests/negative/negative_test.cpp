#include "smaug/kem.hpp"

#include <gtest/gtest.h>

TEST(Negative, RejectsBadLevelBackendAndLengths) {
  smaug::Level level;
  EXPECT_FALSE(smaug::parse_level(2, level));
  EXPECT_TRUE(smaug::parse_level(5, level));
  smaug::Backend backend;
  EXPECT_FALSE(smaug::parse_backend("gpu", backend));
  smaug::KemCoins coins;
  if (!smaug::backend_available(smaug::Backend::CudaSparse)) {
    auto missing = smaug::keygen_deterministic(smaug::Level::Smaug128, smaug::Backend::CudaSparse, coins);
    EXPECT_FALSE(missing.ok());
    EXPECT_EQ(missing.status().code, smaug::Errc::BackendUnavailable);
  } else {
    auto present = smaug::keygen_deterministic(smaug::Level::Smaug128, smaug::Backend::CudaSparse, coins);
    EXPECT_TRUE(present.ok()) << present.status().detail;
  }

  smaug::PublicKey pk;
  pk.level = smaug::Level::Smaug128;
  pk.bytes.assign(10, 1);
  smaug::EncapCoins encap;
  auto enc = smaug::encapsulate_deterministic(pk, smaug::Backend::CpuDense, encap);
  EXPECT_FALSE(enc.ok());
  EXPECT_EQ(enc.status().code, smaug::Errc::MalformedInput);

  smaug::SecretKey sk;
  sk.level = smaug::Level::Smaug128;
  sk.bytes.assign(4, 2);
  smaug::Ciphertext ct;
  ct.level = smaug::Level::Smaug128;
  ct.bytes.assign(smaug::parameters_for(smaug::Level::Smaug128).ciphertext_bytes, 3);
  auto dec = smaug::decapsulate(sk, pk, ct, smaug::Backend::CpuDense);
  EXPECT_FALSE(dec.ok());
}

TEST(Negative, CrossLevelIsMalformed) {
  smaug::KemCoins coins;
  coins.seed.fill(9);
  auto keys = smaug::keygen_deterministic(smaug::Level::Smaug128, smaug::Backend::CpuDense, coins);
  ASSERT_TRUE(keys.ok());
  smaug::EncapCoins encap;
  auto enc = smaug::encapsulate_deterministic(keys.value().public_key, smaug::Backend::CpuDense, encap);
  ASSERT_TRUE(enc.ok());
  auto other = smaug::keygen_deterministic(smaug::Level::Smaug192, smaug::Backend::CpuDense, coins);
  ASSERT_TRUE(other.ok());
  auto mixed = smaug::decapsulate(other.value().secret_key, keys.value().public_key, enc.value().ciphertext,
                                  smaug::Backend::CpuDense);
  EXPECT_FALSE(mixed.ok());
}
