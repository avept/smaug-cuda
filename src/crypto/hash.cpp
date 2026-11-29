#include "smaug/crypto/hash.hpp"

#include "smaug/error.hpp"

#include <openssl/evp.h>

#include <memory>

namespace smaug::crypto {
namespace {

struct MdCtx {
  EVP_MD_CTX* ctx = EVP_MD_CTX_new();
  MdCtx() = default;
  MdCtx(const MdCtx&) = delete;
  MdCtx& operator=(const MdCtx&) = delete;
  ~MdCtx() { EVP_MD_CTX_free(ctx); }
};

void digest_fixed(const EVP_MD* algorithm, std::span<const std::uint8_t> data,
                  std::span<std::uint8_t> out) {
  MdCtx ctx;
  if (ctx.ctx == nullptr) {
    throw CryptoFailure("EVP_MD_CTX_new failed");
  }
  if (EVP_DigestInit_ex(ctx.ctx, algorithm, nullptr) != 1) {
    throw CryptoFailure("EVP_DigestInit_ex failed");
  }
  if (!data.empty() && EVP_DigestUpdate(ctx.ctx, data.data(), data.size()) != 1) {
    throw CryptoFailure("EVP_DigestUpdate failed");
  }
  if ((EVP_MD_get_flags(algorithm) & EVP_MD_FLAG_XOF) != 0) {
    if (EVP_DigestFinalXOF(ctx.ctx, out.data(), out.size()) != 1) {
      throw CryptoFailure("EVP_DigestFinalXOF failed");
    }
    return;
  }
  unsigned length = 0;
  if (out.size() < static_cast<std::size_t>(EVP_MD_get_size(algorithm))) {
    throw CryptoFailure("digest output buffer is too small");
  }
  if (EVP_DigestFinal_ex(ctx.ctx, out.data(), &length) != 1) {
    throw CryptoFailure("EVP_DigestFinal_ex failed");
  }
}

}  // namespace

std::array<std::uint8_t, 32> sha256(std::span<const std::uint8_t> data) {
  std::array<std::uint8_t, 32> out{};
  digest_fixed(EVP_sha256(), data, out);
  return out;
}

std::array<std::uint8_t, 32> sha3_256(std::span<const std::uint8_t> data) {
  std::array<std::uint8_t, 32> out{};
  digest_fixed(EVP_sha3_256(), data, out);
  return out;
}

std::array<std::uint8_t, 64> sha3_512(std::span<const std::uint8_t> data) {
  std::array<std::uint8_t, 64> out{};
  digest_fixed(EVP_sha3_512(), data, out);
  return out;
}

void shake128(std::span<const std::uint8_t> data, std::span<std::uint8_t> out) {
  digest_fixed(EVP_shake128(), data, out);
}

void shake256(std::span<const std::uint8_t> data, std::span<std::uint8_t> out) {
  digest_fixed(EVP_shake256(), data, out);
}

}  // namespace smaug::crypto
