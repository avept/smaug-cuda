#include "smaug/math/mod.hpp"
#include "smaug/math/poly.hpp"
#include "smaug/math/rounding.hpp"
#include "smaug/math/sparse.hpp"
#include "support/oracle.hpp"

#include <gtest/gtest.h>

#include <random>

namespace {

using smaug::kDegree;
using smaug::kModulusP;
using smaug::kModulusQ;
using smaug::Poly;
using smaug::PolyP;
using smaug::PolyQ;

TEST(ModularArithmetic, BoundariesAndIdentities) {
  const std::uint16_t moduli[] = {2, 13, 256, 1024};
  for (std::uint16_t modulus : moduli) {
    EXPECT_EQ(smaug::math::normalize(0, modulus), 0);
    EXPECT_EQ(smaug::math::normalize(modulus - 1, modulus), modulus - 1);
    EXPECT_EQ(smaug::math::normalize(modulus, modulus), 0);
    EXPECT_EQ(smaug::math::normalize(modulus + 1, modulus), 1);
    EXPECT_EQ(smaug::math::normalize(-1, modulus), modulus - 1);
    EXPECT_EQ(smaug::math::normalize(-static_cast<std::int64_t>(modulus), modulus), 0);
    if (modulus > 5) {
      EXPECT_EQ(smaug::math::normalize(-static_cast<std::int64_t>(modulus) - 5, modulus),
                static_cast<std::uint16_t>(modulus - 5));
    }
    EXPECT_EQ(smaug::math::add_mod(modulus - 1, 1, modulus), 0);
    EXPECT_EQ(smaug::math::sub_mod(0, 1, modulus), modulus - 1);
    EXPECT_EQ(smaug::math::neg_mod(0, modulus), 0);
    EXPECT_EQ(smaug::math::neg_mod(1, modulus), modulus - 1);
    EXPECT_EQ(smaug::math::mul_mod(modulus - 1, modulus - 1, modulus), 1);
  }
}

TEST(ModularArithmetic, ExhaustiveSmallModulus) {
  constexpr std::uint16_t kMod = 13;
  for (std::uint16_t a = 0; a < kMod; ++a) {
    for (std::uint16_t b = 0; b < kMod; ++b) {
      EXPECT_EQ(smaug::math::add_mod(a, b, kMod), static_cast<std::uint16_t>((a + b) % kMod));
      EXPECT_EQ(smaug::math::mul_mod(a, b, kMod), static_cast<std::uint16_t>((a * b) % kMod));
      EXPECT_EQ(smaug::math::add_mod(smaug::math::add_mod(a, b, kMod), 3, kMod),
                smaug::math::add_mod(a, smaug::math::add_mod(b, 3, kMod), kMod));
      EXPECT_EQ(smaug::math::mul_mod(a, smaug::math::add_mod(b, 4, kMod), kMod),
                smaug::math::add_mod(smaug::math::mul_mod(a, b, kMod), smaug::math::mul_mod(a, 4, kMod), kMod));
    }
  }
}

TEST(PolynomialArithmetic, NegacyclicIdentities) {
  const PolyQ x255 = smaug::poly_monomial<kModulusQ>(255);
  const PolyQ x1 = smaug::poly_monomial<kModulusQ>(1);
  const PolyQ x2 = smaug::poly_monomial<kModulusQ>(2);
  const PolyQ x128 = smaug::poly_monomial<kModulusQ>(128);
  const PolyQ minus_one = smaug::poly_mul_schoolbook(x255, x1);
  EXPECT_EQ(minus_one.coeffs[0], 1023);
  const PolyQ minus_x = smaug::poly_mul_schoolbook(x255, x2);
  EXPECT_EQ(minus_x.coeffs[1], 1023);
  EXPECT_EQ(smaug::poly_mul_schoolbook(x128, x128).coeffs[0], 1023);

  const PolyP p255 = smaug::poly_monomial<kModulusP>(255);
  const PolyP p1 = smaug::poly_monomial<kModulusP>(1);
  EXPECT_EQ(smaug::poly_mul_schoolbook(p255, p1).coeffs[0], 255);
}

TEST(PolynomialArithmetic, ZeroConstantAndOracle) {
  PolyQ zero;
  PolyQ constant = smaug::poly_monomial<kModulusQ>(0, 7);
  EXPECT_EQ(smaug::poly_mul_schoolbook(zero, constant).coeffs, zero.coeffs);
  EXPECT_EQ(smaug::poly_add(constant, zero).coeffs, constant.coeffs);
  EXPECT_TRUE(smaug::poly_equal(smaug::poly_sub(constant, constant), zero));
  EXPECT_TRUE(smaug::poly_equal(smaug::poly_neg(smaug::poly_neg(constant)), constant));

  std::mt19937 rng(0x5A0Au);
  std::uniform_int_distribution<int> coeff(0, kModulusQ - 1);
  for (int trial = 0; trial < 20; ++trial) {
    PolyQ a;
    PolyQ b;
    PolyQ c;
    for (std::size_t i = 0; i < kDegree; ++i) {
      a.coeffs[i] = static_cast<std::uint16_t>(coeff(rng));
      b.coeffs[i] = static_cast<std::uint16_t>(coeff(rng));
      c.coeffs[i] = static_cast<std::uint16_t>(coeff(rng));
    }
    const PolyQ ab = smaug::poly_mul_schoolbook(a, b);
    EXPECT_TRUE(smaug::poly_equal(ab, smaug::test::oracle_mul(a, b))) << "seed 0x5A0A trial " << trial;
    EXPECT_TRUE(smaug::poly_equal(ab, smaug::poly_mul_schoolbook(b, a)));
    EXPECT_TRUE(smaug::poly_equal(smaug::poly_mul_schoolbook(smaug::poly_add(a, b), c),
                                  smaug::poly_add(smaug::poly_mul_schoolbook(a, c), smaug::poly_mul_schoolbook(b, c))));
  }
}

TEST(PolynomialArithmetic, DenseMatchesSparseTernary) {
  PolyQ dense;
  for (std::size_t i = 0; i < kDegree; ++i) {
    dense.coeffs[i] = static_cast<std::uint16_t>((i * 17) % kModulusQ);
  }
  std::array<std::int8_t, kDegree> signs{};
  signs[1] = 1;
  signs[20] = -1;
  signs[255] = 1;
  signs[128] = -1;
  smaug::SparsePoly sparse;
  ASSERT_TRUE(smaug::sparse_from_signed(signs, 4, sparse));
  const PolyQ dense_secret = smaug::sparse_to_dense<kModulusQ>(sparse);
  EXPECT_TRUE(smaug::poly_equal(smaug::poly_mul_sparse(dense, sparse),
                                smaug::poly_mul_schoolbook(dense, dense_secret)));
}

TEST(MatrixArithmetic, NonSymmetricTranspose) {
  constexpr std::size_t kRank = 2;
  std::vector<PolyQ> matrix(kRank * kRank);
  matrix[0] = smaug::poly_monomial<kModulusQ>(0, 1);
  matrix[1] = smaug::poly_monomial<kModulusQ>(1, 1);
  matrix[2] = smaug::poly_monomial<kModulusQ>(2, 1);
  matrix[3] = smaug::poly_monomial<kModulusQ>(0, 3);
  std::vector<PolyQ> vector(kRank);
  vector[0] = smaug::poly_monomial<kModulusQ>(0, 1);
  vector[1] = smaug::poly_monomial<kModulusQ>(0, 1);
  std::vector<PolyQ> direct;
  std::vector<PolyQ> transposed;
  smaug::matvec_dense<kModulusQ>(matrix, kRank, vector, direct, false);
  smaug::matvec_dense<kModulusQ>(matrix, kRank, vector, transposed, true);
  EXPECT_EQ(direct[0].coeffs[0], 1);
  EXPECT_EQ(direct[0].coeffs[1], 1);
  EXPECT_EQ(direct[1].coeffs[2], 1);
  EXPECT_EQ(direct[1].coeffs[0], 3);
  EXPECT_EQ(transposed[0].coeffs[0], 1);
  EXPECT_EQ(transposed[0].coeffs[2], 1);
  EXPECT_EQ(transposed[1].coeffs[1], 1);
  EXPECT_EQ(transposed[1].coeffs[0], 3);
  EXPECT_NE(direct[0].coeffs, transposed[0].coeffs);
}

TEST(Rounding, ExhaustiveCanonicalResidues) {
  for (unsigned value = 0; value < kModulusQ; ++value) {
    const auto got = smaug::round_q_to_p_coeff(static_cast<std::uint16_t>(value));
    const unsigned expected = ((value + 2) >> 2) & 0xFF;
    EXPECT_EQ(got, expected);
    EXPECT_LT(got, kModulusP);
  }
  for (unsigned value = 0; value < kModulusP; ++value) {
    const auto got = smaug::round_p_to_t_coeff(static_cast<std::uint16_t>(value));
    const unsigned expected = ((value + 64) >> 7) & 1u;
    EXPECT_EQ(got, expected);
  }
  std::uint8_t message[32];
  for (int i = 0; i < 32; ++i) {
    message[i] = static_cast<std::uint8_t>(0xA5 ^ i);
  }
  const PolyQ embedded = smaug::message_to_rq(message);
  EXPECT_EQ(embedded.coeffs[0], 512);
  EXPECT_EQ(embedded.coeffs[1], 0);
  EXPECT_EQ(embedded.coeffs[2], 512);
}

}  // namespace
