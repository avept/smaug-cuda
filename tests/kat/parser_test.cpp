#include "support/kat_io.hpp"

#include <gtest/gtest.h>

#include <fstream>
#include <string>

namespace {

std::string write_temp(const std::string& name, const std::string& body) {
  const std::string path = std::string("/tmp/") + name;
  std::ofstream out(path);
  out << body;
  return path;
}

const char* kMinimal =
    "# SMAUG1_KEM\n\ncount = 0\nseed = 000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000\n"
    "pk = 00\nsk = 00\nct = 00\nss = 0000000000000000000000000000000000000000000000000000000000000000\n";

}  // namespace

TEST(KatParser, RejectsMalformedCases) {
  std::vector<smaug::test::KatVector> vectors;
  auto duplicate = write_temp("smaug-dup-field.rsp",
                              std::string("# SMAUG1_KEM\ncount = 0\nseed = ") + std::string(96, 'A') +
                                  "\npk = AA\npk = BB\nsk = CC\nct = DD\nss = " + std::string(64, 'E') + "\n");
  EXPECT_FALSE(smaug::test::load_kat_file(duplicate, vectors).ok());

  auto bad_count = write_temp("smaug-bad-count.rsp", "count = xyz\n");
  EXPECT_FALSE(smaug::test::load_kat_file(bad_count, vectors).ok());

  auto negative = write_temp("smaug-neg-count.rsp", "count = -1\n");
  EXPECT_FALSE(smaug::test::load_kat_file(negative, vectors).ok());

  auto short_seed = write_temp(
      "smaug-short.rsp",
      "# SMAUG1_KEM\ncount = 0\nseed = AA\npk = 00\nsk = 00\nct = 00\nss = " + std::string(64, 'B') + "\n");
  EXPECT_FALSE(smaug::test::load_kat_file(short_seed, vectors).ok());

  auto repeated = write_temp("smaug-repeated.rsp", std::string(kMinimal) + "\n" + kMinimal);
  EXPECT_FALSE(smaug::test::load_kat_file(repeated, vectors).ok());
}
