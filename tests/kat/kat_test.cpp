#include "smaug/crypto/drbg.hpp"
#include "smaug/crypto/hash.hpp"
#include "smaug/kem.hpp"
#include "support/kat_io.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <tuple>
#include <vector>

namespace {

std::string kat_path(const char* level_dir, const char* name) {
  return std::string(SMAUG_SOURCE_DIR) + "/tests/kat/vectors/" + level_dir + "/" + name;
}

std::vector<std::uint8_t> read_file(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(input), {});
}

void expect_sha256(const std::string& path, const char* expected_hex) {
  const auto bytes = read_file(path);
  const auto digest = smaug::crypto::sha256(bytes);
  std::vector<std::uint8_t> expected;
  ASSERT_TRUE(smaug::from_hex(expected_hex, expected).ok());
  EXPECT_TRUE(std::equal(digest.begin(), digest.end(), expected.begin())) << path;
}

struct LevelFiles {
  smaug::Level level;
  const char* dir;
  const char* rsp;
  const char* sha;
  int cases;
};

const LevelFiles kLevels[] = {
    {smaug::Level::Smaug128, "smaug128", "PQCkemKAT_174.rsp",
     "2079690a18dea7e1e2ce68ede894b219441cba38d796c0d9d2c1adc774f344b8", 100},
    {smaug::Level::Smaug192, "smaug192", "PQCkemKAT_185.rsp",
     "26be87719b9792d35881d57a8e37b63e5a82690e68b92e5721cb777140c47b61", 100},
    {smaug::Level::Smaug256, "smaug256", "PQCkemKAT_182.rsp",
     "1d2655cae86f928fad465a8ff3c3d6acf86a8e67ba496c663383e5d51aec6329", 100},
};

TEST(KatFiles, ChecksumsAndRepeatedSecrets) {
  for (const LevelFiles& spec : kLevels) {
    const std::string path = kat_path(spec.dir, spec.rsp);
    expect_sha256(path, spec.sha);
    std::vector<smaug::test::KatVector> vectors;
    const auto loaded = smaug::test::load_kat_file(path, vectors);
    ASSERT_TRUE(loaded.ok()) << loaded.detail;
    ASSERT_EQ(vectors.size(), static_cast<std::size_t>(spec.cases));
    const auto params = smaug::parameters_for(spec.level);
    std::vector<int> seen(static_cast<std::size_t>(spec.cases), 0);
    for (const auto& vector : vectors) {
      ASSERT_GE(vector.count, 0);
      ASSERT_LT(vector.count, spec.cases);
      EXPECT_EQ(++seen[static_cast<std::size_t>(vector.count)], 1) << "duplicate " << vector.count;
      EXPECT_EQ(vector.seed.size(), smaug::kKatSeedBytes);
      EXPECT_EQ(vector.pk.size(), params.public_key_bytes);
      EXPECT_EQ(vector.sk.size(), params.kem_secret_bytes);
      EXPECT_EQ(vector.ct.size(), params.ciphertext_bytes);
      EXPECT_EQ(vector.ss.size(), smaug::kSharedSecretBytes);
      const std::size_t block = params.secret_weight;
      for (std::size_t poly = 1; poly < params.rank; ++poly) {
        EXPECT_TRUE(std::equal(vector.sk.begin(), vector.sk.begin() + static_cast<std::ptrdiff_t>(block),
                               vector.sk.begin() + static_cast<std::ptrdiff_t>(poly * block)))
            << spec.dir << " count " << vector.count;
      }
      const std::size_t neg = params.secret_weight * params.rank;
      for (std::size_t poly = 1; poly < params.rank; ++poly) {
        EXPECT_EQ(vector.sk[neg], vector.sk[neg + poly]) << spec.dir << " count " << vector.count;
      }
    }
  }
}

void run_kat_case(smaug::Level level, smaug::Backend backend, const smaug::test::KatVector& vector) {
  ASSERT_EQ(vector.seed.size(), 48u);
  std::span<const std::uint8_t, 48> entropy(vector.seed.data(), 48);
  smaug::crypto::KatDrbg drbg(entropy);
  auto keys = smaug::keygen(level, backend, drbg);
  ASSERT_TRUE(keys.ok()) << keys.status().detail;
  EXPECT_EQ(keys.value().public_key.bytes, vector.pk)
      << smaug::level_name(level) << " count " << vector.count << " pk "
      << smaug::test::first_mismatch(vector.pk, keys.value().public_key.bytes);
  EXPECT_EQ(keys.value().secret_key.bytes, vector.sk)
      << smaug::level_name(level) << " count " << vector.count << " sk "
      << smaug::test::first_mismatch(vector.sk, keys.value().secret_key.bytes);
  auto enc = smaug::encapsulate(keys.value().public_key, backend, drbg);
  ASSERT_TRUE(enc.ok()) << enc.status().detail;
  EXPECT_EQ(enc.value().ciphertext.bytes, vector.ct)
      << smaug::level_name(level) << " count " << vector.count << " ct "
      << smaug::test::first_mismatch(vector.ct, enc.value().ciphertext.bytes);
  EXPECT_EQ(std::vector<std::uint8_t>(enc.value().shared_secret.bytes.begin(), enc.value().shared_secret.bytes.end()),
            vector.ss)
      << smaug::level_name(level) << " count " << vector.count << " ss";
  auto dec = smaug::decapsulate(keys.value().secret_key, keys.value().public_key, enc.value().ciphertext, backend);
  ASSERT_TRUE(dec.ok());
  EXPECT_EQ(std::vector<std::uint8_t>(dec.value().bytes.begin(), dec.value().bytes.end()), vector.ss);
}

class OfficialKatTest : public ::testing::TestWithParam<std::tuple<smaug::Level, smaug::Backend, const char*, const char*>> {};

TEST_P(OfficialKatTest, AllCases) {
  const auto level = std::get<0>(GetParam());
  const auto backend = std::get<1>(GetParam());
  if (!smaug::backend_available(backend)) {
    GTEST_SKIP() << smaug::backend_name(backend) << " is not available";
  }
  std::vector<smaug::test::KatVector> vectors;
  const auto loaded = smaug::test::load_kat_file(kat_path(std::get<2>(GetParam()), std::get<3>(GetParam())), vectors);
  ASSERT_TRUE(loaded.ok()) << loaded.detail;
  ASSERT_EQ(vectors.size(), 100u);
  for (const auto& vector : vectors) {
    run_kat_case(level, backend, vector);
  }
}

INSTANTIATE_TEST_SUITE_P(
    Cpu, OfficialKatTest,
    ::testing::Values(
        std::make_tuple(smaug::Level::Smaug128, smaug::Backend::CpuDense, "smaug128", "PQCkemKAT_174.rsp"),
        std::make_tuple(smaug::Level::Smaug192, smaug::Backend::CpuDense, "smaug192", "PQCkemKAT_185.rsp"),
        std::make_tuple(smaug::Level::Smaug256, smaug::Backend::CpuDense, "smaug256", "PQCkemKAT_182.rsp"),
        std::make_tuple(smaug::Level::Smaug128, smaug::Backend::CpuSparse, "smaug128", "PQCkemKAT_174.rsp"),
        std::make_tuple(smaug::Level::Smaug192, smaug::Backend::CpuSparse, "smaug192", "PQCkemKAT_185.rsp"),
        std::make_tuple(smaug::Level::Smaug256, smaug::Backend::CpuSparse, "smaug256", "PQCkemKAT_182.rsp"),
        std::make_tuple(smaug::Level::Smaug128, smaug::Backend::CudaDense, "smaug128", "PQCkemKAT_174.rsp"),
        std::make_tuple(smaug::Level::Smaug192, smaug::Backend::CudaDense, "smaug192", "PQCkemKAT_185.rsp"),
        std::make_tuple(smaug::Level::Smaug256, smaug::Backend::CudaDense, "smaug256", "PQCkemKAT_182.rsp"),
        std::make_tuple(smaug::Level::Smaug128, smaug::Backend::CudaSparse, "smaug128", "PQCkemKAT_174.rsp"),
        std::make_tuple(smaug::Level::Smaug192, smaug::Backend::CudaSparse, "smaug192", "PQCkemKAT_185.rsp"),
        std::make_tuple(smaug::Level::Smaug256, smaug::Backend::CudaSparse, "smaug256", "PQCkemKAT_182.rsp")));

}  // namespace
