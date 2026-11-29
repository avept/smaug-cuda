#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace smaug {

inline constexpr std::size_t kDegree = 256;
inline constexpr std::uint16_t kModulusQ = 1024;
inline constexpr std::uint16_t kModulusP = 256;
inline constexpr std::uint16_t kModulusT = 2;
inline constexpr std::size_t kSharedSecretBytes = 32;
inline constexpr std::size_t kMessageBytes = 32;
inline constexpr std::size_t kKatSeedBytes = 48;
inline constexpr std::size_t kMatrixSeedBytes = 32;
inline constexpr std::size_t kRejectionBytes = 32;
inline constexpr std::size_t kRqBytes = (10 * kDegree) / 8;  // 320
inline constexpr std::size_t kRpBytes = kDegree;             // 256
inline constexpr double kGaussianSigma = 1.0625;

enum class Level { Smaug128 = 1, Smaug192 = 3, Smaug256 = 5 };

struct Parameters {
  Level level = Level::Smaug128;
  int security_level = 1;
  std::size_t rank = 2;
  std::size_t secret_weight = 70;
  std::size_t ephemeral_weight = 66;
  std::size_t public_key_bytes = 0;
  std::size_t pke_secret_bytes = 0;
  std::size_t kem_secret_bytes = 0;
  std::size_t ciphertext_bytes = 0;
  std::size_t matrix_polynomials = 0;
  std::size_t packed_matrix_bytes = 0;
};

inline constexpr Parameters parameters_for(Level level) {
  Parameters params;
  params.level = level;
  switch (level) {
    case Level::Smaug128:
      params.security_level = 1;
      params.rank = 2;
      params.secret_weight = 70;
      params.ephemeral_weight = 66;
      break;
    case Level::Smaug192:
      params.security_level = 3;
      params.rank = 3;
      params.secret_weight = 50;
      params.ephemeral_weight = 49;
      break;
    case Level::Smaug256:
      params.security_level = 5;
      params.rank = 5;
      params.secret_weight = 29;
      params.ephemeral_weight = 28;
      break;
  }
  params.public_key_bytes = kMatrixSeedBytes + kRqBytes * params.rank;
  params.pke_secret_bytes = params.secret_weight * params.rank + params.rank;
  params.kem_secret_bytes = params.pke_secret_bytes + kRejectionBytes;
  params.ciphertext_bytes = kRpBytes * (params.rank + 1);
  params.matrix_polynomials = params.rank * params.rank;
  params.packed_matrix_bytes = kRqBytes * params.matrix_polynomials;
  return params;
}

inline bool parse_level(int security_level, Level& out) {
  switch (security_level) {
    case 1:
      out = Level::Smaug128;
      return true;
    case 3:
      out = Level::Smaug192;
      return true;
    case 5:
      out = Level::Smaug256;
      return true;
    default:
      return false;
  }
}

inline std::string_view level_name(Level level) {
  switch (level) {
    case Level::Smaug128:
      return "SMAUG128";
    case Level::Smaug192:
      return "SMAUG192";
    case Level::Smaug256:
      return "SMAUG256";
  }
  return "SMAUG";
}

inline void check_parameter_sizes() {
  static_assert(parameters_for(Level::Smaug128).public_key_bytes == 672);
  static_assert(parameters_for(Level::Smaug192).public_key_bytes == 992);
  static_assert(parameters_for(Level::Smaug256).public_key_bytes == 1632);
  static_assert(parameters_for(Level::Smaug128).pke_secret_bytes == 142);
  static_assert(parameters_for(Level::Smaug192).pke_secret_bytes == 153);
  static_assert(parameters_for(Level::Smaug256).pke_secret_bytes == 150);
  static_assert(parameters_for(Level::Smaug128).kem_secret_bytes == 174);
  static_assert(parameters_for(Level::Smaug192).kem_secret_bytes == 185);
  static_assert(parameters_for(Level::Smaug256).kem_secret_bytes == 182);
  static_assert(parameters_for(Level::Smaug128).ciphertext_bytes == 768);
  static_assert(parameters_for(Level::Smaug192).ciphertext_bytes == 1024);
  static_assert(parameters_for(Level::Smaug256).ciphertext_bytes == 1536);
  static_assert(parameters_for(Level::Smaug128).packed_matrix_bytes == 1280);
  static_assert(parameters_for(Level::Smaug192).packed_matrix_bytes == 2880);
  static_assert(parameters_for(Level::Smaug256).packed_matrix_bytes == 8000);
  static_assert(kRqBytes == 320);
  static_assert(kRpBytes == 256);
}

}  // namespace smaug
