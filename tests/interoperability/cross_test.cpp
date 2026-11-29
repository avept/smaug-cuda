#include "smaug/kem.hpp"

#include <gtest/gtest.h>

#include <vector>

TEST(Interoperability, BackendTriples) {
  std::vector<smaug::Backend> backends = {smaug::Backend::CpuDense, smaug::Backend::CpuSparse};
  if (smaug::backend_available(smaug::Backend::CudaDense)) {
    backends.push_back(smaug::Backend::CudaDense);
  }
  if (smaug::backend_available(smaug::Backend::CudaSparse)) {
    backends.push_back(smaug::Backend::CudaSparse);
  }
  const smaug::Level levels[] = {smaug::Level::Smaug128, smaug::Level::Smaug192, smaug::Level::Smaug256};
  for (smaug::Level level : levels) {
    smaug::KemCoins coins;
    coins.seed.fill(0x42);
    coins.rejection.fill(0x24);
    smaug::EncapCoins encap;
    for (std::size_t i = 0; i < encap.message.bytes.size(); ++i) {
      encap.message.bytes[i] = static_cast<std::uint8_t>(i);
    }
    for (smaug::Backend key_backend : backends) {
      auto keys = smaug::keygen_deterministic(level, key_backend, coins);
      ASSERT_TRUE(keys.ok()) << keys.status().detail;
      for (smaug::Backend enc_backend : backends) {
        auto encapsulated = smaug::encapsulate_deterministic(keys.value().public_key, enc_backend, encap);
        ASSERT_TRUE(encapsulated.ok()) << encapsulated.status().detail;
        for (smaug::Backend dec_backend : backends) {
          auto recovered = smaug::decapsulate(keys.value().secret_key, keys.value().public_key,
                                              encapsulated.value().ciphertext, dec_backend);
          ASSERT_TRUE(recovered.ok()) << smaug::level_name(level) << " " << smaug::backend_name(key_backend)
                                     << " -> " << smaug::backend_name(enc_backend) << " -> "
                                     << smaug::backend_name(dec_backend) << " " << recovered.status().detail;
          EXPECT_EQ(recovered.value().bytes, encapsulated.value().shared_secret.bytes);
        }
      }
    }
  }
}
