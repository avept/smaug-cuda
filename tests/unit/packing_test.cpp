#include "smaug/math/packing.hpp"
#include "smaug/math/poly.hpp"
#include "smaug/math/sparse.hpp"

#include <gtest/gtest.h>

#include <random>

TEST(Packing, RqSingleCoefficientBitPositions) {
  smaug::PolyQ poly;
  poly.coeffs[0] = 0x3FF;
  std::vector<std::uint8_t> bytes(smaug::kRqBytes);
  smaug::pack_rq(poly, bytes);
  EXPECT_EQ(bytes[0], 0xFF);
  EXPECT_EQ(bytes[4] & 0x03, 0x03);
  EXPECT_EQ(bytes[1], 0);
  const smaug::PolyQ decoded = smaug::unpack_rq(bytes);
  EXPECT_EQ(decoded.coeffs[0], 0x3FF);
  EXPECT_EQ(decoded.coeffs[1], 0);

  poly = {};
  poly.coeffs[1] = 0x200;
  smaug::pack_rq(poly, bytes);
  EXPECT_EQ(bytes[1], 0x00);
  EXPECT_EQ((bytes[4] >> 2) & 0x03, 0x02);
  EXPECT_EQ(smaug::unpack_rq(bytes).coeffs[1], 0x200);

  poly = {};
  poly.coeffs[3] = 1;
  smaug::pack_rq(poly, bytes);
  EXPECT_EQ(bytes[3], 1);
  EXPECT_EQ(bytes[4], 0);
}

TEST(Packing, RoundTripAndSizes) {
  std::mt19937 rng(0x1234);
  std::uniform_int_distribution<int> qdist(0, smaug::kModulusQ - 1);
  std::uniform_int_distribution<int> pdist(0, smaug::kModulusP - 1);
  smaug::PolyQ rq;
  smaug::PolyP rp;
  for (std::size_t i = 0; i < smaug::kDegree; ++i) {
    rq.coeffs[i] = static_cast<std::uint16_t>(qdist(rng));
    rp.coeffs[i] = static_cast<std::uint16_t>(pdist(rng));
  }
  std::vector<std::uint8_t> rq_bytes(smaug::kRqBytes);
  std::vector<std::uint8_t> rp_bytes(smaug::kRpBytes);
  smaug::pack_rq(rq, rq_bytes);
  smaug::pack_rp(rp, rp_bytes);
  EXPECT_EQ(rq_bytes.size(), 320u);
  EXPECT_EQ(rp_bytes.size(), 256u);
  EXPECT_EQ(smaug::unpack_rq(rq_bytes).coeffs, rq.coeffs);
  EXPECT_EQ(smaug::unpack_rp(rp_bytes).coeffs, rp.coeffs);
}

TEST(Packing, SparseMetadataRejection) {
  const auto params = smaug::parameters_for(smaug::Level::Smaug128);
  std::vector<std::uint8_t> bytes(params.pke_secret_bytes, 0);
  for (std::size_t i = 0; i < params.secret_weight; ++i) {
    bytes[i] = static_cast<std::uint8_t>(i);
    bytes[params.secret_weight + i] = static_cast<std::uint8_t>(i);
  }
  bytes[params.secret_weight * 2] = static_cast<std::uint8_t>(params.secret_weight);
  bytes[params.secret_weight * 2 + 1] = static_cast<std::uint8_t>(params.secret_weight);
  std::vector<smaug::SparsePoly> secret;
  EXPECT_TRUE(smaug::unpack_sparse_vector(bytes, params.rank, params.secret_weight, secret).ok());

  auto truncated = bytes;
  truncated.pop_back();
  EXPECT_FALSE(smaug::unpack_sparse_vector(truncated, params.rank, params.secret_weight, secret).ok());

  auto bad_start = bytes;
  bad_start[params.secret_weight * 2] = static_cast<std::uint8_t>(params.secret_weight + 1);
  EXPECT_FALSE(smaug::unpack_sparse_vector(bad_start, params.rank, params.secret_weight, secret).ok());

  auto duplicated = bytes;
  duplicated[1] = duplicated[0];
  EXPECT_FALSE(smaug::unpack_sparse_vector(duplicated, params.rank, params.secret_weight, secret).ok());
}

TEST(Parameters, OfficialSizes) {
  smaug::check_parameter_sizes();
  EXPECT_EQ(smaug::parameters_for(smaug::Level::Smaug128).kem_secret_bytes, 174u);
  EXPECT_EQ(smaug::parameters_for(smaug::Level::Smaug192).kem_secret_bytes, 185u);
  EXPECT_EQ(smaug::parameters_for(smaug::Level::Smaug256).kem_secret_bytes, 182u);
}
