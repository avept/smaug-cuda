#include "protocol/arith.hpp"

#include "smaug/kem.hpp"
#include "smaug/workspace.hpp"

#include <gtest/gtest.h>

#include <array>
#include <vector>

namespace {

class SplitMix final : public smaug::RandomBytes {
 public:
  explicit SplitMix(std::uint64_t seed) : state_(seed) {}
  void fill(std::span<std::uint8_t> out) override {
    for (auto& byte : out) {
      state_ += 0x9E3779B97F4A7C15ULL;
      std::uint64_t mixed = state_;
      mixed = (mixed ^ (mixed >> 30)) * 0xBF58476D1CE4E5B9ULL;
      mixed = (mixed ^ (mixed >> 27)) * 0x94D049BB133111EBULL;
      mixed ^= mixed >> 31;
      byte = static_cast<std::uint8_t>(mixed);
    }
  }
  void reset(std::uint64_t seed) { state_ = seed; }

 private:
  std::uint64_t state_;
};

std::vector<smaug::Backend> backends() {
  std::vector<smaug::Backend> out = {smaug::Backend::CpuDense, smaug::Backend::CpuSparse};
  if (smaug::backend_available(smaug::Backend::CudaDense)) {
    out.push_back(smaug::Backend::CudaDense);
  }
  if (smaug::backend_available(smaug::Backend::CudaSparse)) {
    out.push_back(smaug::Backend::CudaSparse);
  }
  return out;
}

}  // namespace

TEST(Batch, ScalarEquivalenceOrderingAndOddSizes) {
  const smaug::Level levels[] = {smaug::Level::Smaug128, smaug::Level::Smaug192, smaug::Level::Smaug256};
  const std::size_t sizes[] = {0, 1, 3, 7, 31};
  for (smaug::Backend backend : backends()) {
    for (smaug::Level level : levels) {
      for (std::size_t size : sizes) {
        SplitMix batch_rng(0xA11CE);
        auto batched = smaug::keygen_batch(level, backend, size, batch_rng);
        ASSERT_TRUE(batched.ok()) << batched.status().detail << " " << smaug::backend_name(backend);
        ASSERT_EQ(batched.value().size(), size);
        SplitMix scalar_rng(0xA11CE);
        for (std::size_t i = 0; i < size; ++i) {
          auto scalar = smaug::keygen(level, backend, scalar_rng);
          ASSERT_TRUE(scalar.ok());
          EXPECT_EQ(scalar.value().public_key.bytes, batched.value()[i].public_key.bytes);
          EXPECT_EQ(scalar.value().secret_key.bytes, batched.value()[i].secret_key.bytes);
        }
      }
    }
  }
}

TEST(Batch, ChunkingWorkspaceReuseAndEncapsulation) {
  smaug::set_test_batch_chunk_jobs(2);
  for (smaug::Backend backend : backends()) {
    SplitMix batch_rng(11);
    auto batched = smaug::keygen_batch(smaug::Level::Smaug128, backend, 5, batch_rng);
    SplitMix scalar_rng(11);
    ASSERT_TRUE(batched.ok()) << batched.status().detail;
    for (std::size_t i = 0; i < 5; ++i) {
      auto scalar = smaug::keygen(smaug::Level::Smaug128, backend, scalar_rng);
      ASSERT_TRUE(scalar.ok());
      EXPECT_EQ(scalar.value().public_key.bytes, batched.value()[i].public_key.bytes);
    }
    smaug::ComputeWorkspace workspace;
    SplitMix first(99);
    SplitMix second(99);
    auto warm_a = smaug::keygen_batch(smaug::Level::Smaug192, backend, 4, first, workspace);
    workspace.reset_timing();
    auto warm_b = smaug::keygen_batch(smaug::Level::Smaug192, backend, 4, second, workspace);
    ASSERT_TRUE(warm_a.ok());
    ASSERT_TRUE(warm_b.ok());
    for (std::size_t i = 0; i < 4; ++i) {
      EXPECT_EQ(warm_a.value()[i].public_key.bytes, warm_b.value()[i].public_key.bytes);
    }
    std::vector<smaug::PublicKey> public_keys;
    std::vector<smaug::SecretKey> secret_keys;
    for (auto& key : warm_a.value()) {
      public_keys.push_back(key.public_key);
      secret_keys.push_back(std::move(key.secret_key));
    }
    SplitMix encap_rng(5);
    auto encapsulated = smaug::encapsulate_batch(public_keys, backend, encap_rng, workspace);
    ASSERT_TRUE(encapsulated.ok()) << encapsulated.status().detail;
    SplitMix encap_scalar(5);
    std::vector<smaug::Ciphertext> ciphertexts;
    for (std::size_t i = 0; i < public_keys.size(); ++i) {
      auto scalar = smaug::encapsulate(public_keys[i], backend, encap_scalar);
      ASSERT_TRUE(scalar.ok());
      EXPECT_EQ(scalar.value().ciphertext.bytes, encapsulated.value()[i].ciphertext.bytes);
      EXPECT_EQ(scalar.value().shared_secret.bytes, encapsulated.value()[i].shared_secret.bytes);
      ciphertexts.push_back(encapsulated.value()[i].ciphertext);
    }
    auto recovered = smaug::decapsulate_batch(secret_keys, public_keys, ciphertexts, backend, workspace);
    ASSERT_TRUE(recovered.ok()) << recovered.status().detail;
    for (std::size_t i = 0; i < recovered.value().size(); ++i) {
      EXPECT_EQ(recovered.value()[i].bytes, encapsulated.value()[i].shared_secret.bytes);
    }
  }
  smaug::set_test_batch_chunk_jobs(0);
}

TEST(Batch, MixedLevelsAndOverflow) {
  smaug::KemCoins coins;
  coins.seed.fill(1);
  auto first = smaug::keygen_deterministic(smaug::Level::Smaug128, smaug::Backend::CpuSparse, coins);
  auto second = smaug::keygen_deterministic(smaug::Level::Smaug192, smaug::Backend::CpuSparse, coins);
  ASSERT_TRUE(first.ok());
  ASSERT_TRUE(second.ok());
  SplitMix rng(1);
  auto mixed = smaug::encapsulate_batch({first.value().public_key, second.value().public_key},
                                        smaug::Backend::CpuSparse, rng);
  EXPECT_FALSE(mixed.ok());
  EXPECT_EQ(mixed.status().code, smaug::Errc::InvalidArgument);
  auto overflow = smaug::keygen_batch(smaug::Level::Smaug256, smaug::Backend::CpuDense,
                                      static_cast<std::size_t>(-1) / 8, rng);
  EXPECT_FALSE(overflow.ok());
  EXPECT_EQ(overflow.status().code, smaug::Errc::AllocationFailure);
}

TEST(BatchArithmetic, CudaMatchesCpu) {
  if (!smaug::backend_available(smaug::Backend::CudaSparse)) {
    GTEST_SKIP() << "CUDA backend is not available";
  }
  smaug::PolyQ poly;
  for (std::size_t i = 0; i < smaug::kDegree; ++i) {
    poly.coeffs[i] = static_cast<std::uint16_t>((i * 19) % smaug::kModulusQ);
  }
  smaug::SparsePoly sparse;
  std::array<std::int8_t, smaug::kDegree> signs{};
  for (int i = 0; i < 20; ++i) {
    signs[static_cast<std::size_t>(i * 5)] = i % 2 == 0 ? 1 : -1;
  }
  ASSERT_TRUE(smaug::sparse_from_signed(signs, 20, sparse));
  std::vector<smaug::PolyQ> matrix(4, poly);
  matrix[1].coeffs[0] = 3;
  matrix[2].coeffs[2] = 9;
  std::vector<smaug::SparsePoly> secret(2, sparse);
  std::vector<smaug::PolyQ> cpu;
  std::vector<smaug::PolyQ> gpu;
  ASSERT_TRUE(smaug::matvec_q_batch(smaug::Backend::CpuSparse, matrix, secret, 1, 2, cpu, true).ok());
  ASSERT_TRUE(smaug::matvec_q_batch(smaug::Backend::CudaSparse, matrix, secret, 1, 2, gpu, true).ok());
  ASSERT_EQ(cpu.size(), gpu.size());
  for (std::size_t i = 0; i < cpu.size(); ++i) {
    EXPECT_EQ(cpu[i].coeffs, gpu[i].coeffs);
  }
  std::vector<smaug::PolyQ> cpu_dense;
  std::vector<smaug::PolyQ> gpu_dense;
  ASSERT_TRUE(smaug::matvec_q_batch(smaug::Backend::CpuDense, matrix, secret, 1, 2, cpu_dense, false).ok());
  ASSERT_TRUE(smaug::matvec_q_batch(smaug::Backend::CudaDense, matrix, secret, 1, 2, gpu_dense, false).ok());
  for (std::size_t i = 0; i < cpu_dense.size(); ++i) {
    EXPECT_EQ(cpu_dense[i].coeffs, gpu_dense[i].coeffs);
  }
}

TEST(BatchArithmetic, TernaryAndDenseProductsMatch) {
  smaug::PolyQ left;
  smaug::PolyQ right;
  for (std::size_t i = 0; i < smaug::kDegree; ++i) {
    left.coeffs[i] = static_cast<std::uint16_t>((i * 17 + 3) % smaug::kModulusQ);
    right.coeffs[i] = static_cast<std::uint16_t>((i * 13 + 9) % smaug::kModulusQ);
  }
  std::array<std::int8_t, smaug::kDegree> signs{};
  for (int i = 0; i < 32; ++i) {
    signs[static_cast<std::size_t>(i * 7 % 256)] = i % 2 == 0 ? 1 : -1;
  }
  int weight = 0;
  for (auto sign : signs) {
    weight += sign != 0;
  }
  smaug::SparsePoly sparse;
  ASSERT_TRUE(smaug::sparse_from_signed(signs, static_cast<std::size_t>(weight), sparse));
  const smaug::PolyQ ternary = smaug::poly_mul_sparse(left, sparse);
  const smaug::PolyQ dense = smaug::poly_mul_schoolbook(left, right);
  const smaug::Backend backends[] = {smaug::Backend::CpuDense, smaug::Backend::CpuSparse, smaug::Backend::CudaDense,
                                    smaug::Backend::CudaSparse};
  for (smaug::Backend backend : backends) {
    if (!smaug::backend_available(backend)) {
      continue;
    }
    smaug::PolyQ product;
    ASSERT_TRUE(smaug::multiply_dense_by_ternary(backend, left, sparse, product).ok());
    EXPECT_EQ(product.coeffs, ternary.coeffs);
  }
  for (smaug::Backend backend : {smaug::Backend::CpuDense, smaug::Backend::CudaDense}) {
    if (!smaug::backend_available(backend)) {
      continue;
    }
    smaug::PolyQ product;
    ASSERT_TRUE(smaug::multiply_dense_by_dense(backend, left, right, product).ok());
    EXPECT_EQ(product.coeffs, dense.coeffs);
  }
  smaug::PolyQ rejected;
  EXPECT_FALSE(smaug::multiply_dense_by_dense(smaug::Backend::CpuSparse, left, right, rejected).ok());
}
