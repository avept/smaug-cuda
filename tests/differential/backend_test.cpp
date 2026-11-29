#include "smaug/kem.hpp"

#include <gtest/gtest.h>

TEST(Differential, CpuDenseMatchesCpuSparse) {
  const smaug::Level levels[] = {smaug::Level::Smaug128, smaug::Level::Smaug192, smaug::Level::Smaug256};
  for (smaug::Level level : levels) {
    smaug::KemCoins coins;
    for (std::size_t i = 0; i < coins.seed.size(); ++i) {
      coins.seed[i] = static_cast<std::uint8_t>(0x11 + i);
      coins.rejection[i] = static_cast<std::uint8_t>(0x80 + i);
    }
    auto dense = smaug::keygen_deterministic(level, smaug::Backend::CpuDense, coins);
    auto sparse = smaug::keygen_deterministic(level, smaug::Backend::CpuSparse, coins);
    ASSERT_TRUE(dense.ok());
    ASSERT_TRUE(sparse.ok());
    EXPECT_EQ(dense.value().public_key.bytes, sparse.value().public_key.bytes);
    EXPECT_EQ(dense.value().secret_key.bytes, sparse.value().secret_key.bytes);
    smaug::EncapCoins encap;
    encap.message.bytes.fill(0x5A);
    auto dense_enc = smaug::encapsulate_deterministic(dense.value().public_key, smaug::Backend::CpuDense, encap);
    auto sparse_enc = smaug::encapsulate_deterministic(sparse.value().public_key, smaug::Backend::CpuSparse, encap);
    ASSERT_TRUE(dense_enc.ok());
    ASSERT_TRUE(sparse_enc.ok());
    EXPECT_EQ(dense_enc.value().ciphertext.bytes, sparse_enc.value().ciphertext.bytes);
    EXPECT_EQ(dense_enc.value().shared_secret.bytes, sparse_enc.value().shared_secret.bytes);
    auto tampered = dense_enc.value().ciphertext;
    tampered.bytes.back() ^= 0xFF;
    auto dense_reject =
        smaug::decapsulate(dense.value().secret_key, dense.value().public_key, tampered, smaug::Backend::CpuDense);
    auto sparse_reject =
        smaug::decapsulate(sparse.value().secret_key, sparse.value().public_key, tampered, smaug::Backend::CpuSparse);
    ASSERT_TRUE(dense_reject.ok());
    ASSERT_TRUE(sparse_reject.ok());
    EXPECT_EQ(dense_reject.value().bytes, sparse_reject.value().bytes);
  }
}
