#include "smaug/crypto/drbg.hpp"

#include "smaug/error.hpp"
#include "smaug/secure.hpp"

#include <openssl/evp.h>

#include <cstring>

namespace smaug::crypto {
namespace {

void aes256_ecb(const std::uint8_t key[32], const std::uint8_t in[16], std::uint8_t out[16]) {
  EVP_CIPHER_CTX* ctx = EVP_CIPHER_CTX_new();
  if (ctx == nullptr) {
    throw CryptoFailure("AES-256 context allocation failed");
  }
  struct Free {
    EVP_CIPHER_CTX* ctx;
    ~Free() { EVP_CIPHER_CTX_free(ctx); }
  } guard{ctx};

  if (EVP_EncryptInit_ex(ctx, EVP_aes_256_ecb(), nullptr, key, nullptr) != 1) {
    throw CryptoFailure("AES-256 initialization failed");
  }
  if (EVP_CIPHER_CTX_set_padding(ctx, 0) != 1) {
    throw CryptoFailure("AES-256 padding disable failed");
  }
  int written = 0;
  if (EVP_EncryptUpdate(ctx, out, &written, in, 16) != 1 || written != 16) {
    throw CryptoFailure("AES-256 block encryption failed");
  }
  int final_written = 0;
  std::uint8_t final_block[16];
  if (EVP_EncryptFinal_ex(ctx, final_block, &final_written) != 1 || final_written != 0) {
    throw CryptoFailure("AES-256 finalization failed");
  }
}

}  // namespace

KatDrbg::KatDrbg(std::span<const std::uint8_t, 48> entropy) {
  key_.fill(0);
  v_.fill(0);
  update(entropy.data());
}

void KatDrbg::increment_v() {
  for (int index = 15; index >= 0; --index) {
    if (v_[static_cast<std::size_t>(index)] == 0xFF) {
      v_[static_cast<std::size_t>(index)] = 0;
    } else {
      ++v_[static_cast<std::size_t>(index)];
      break;
    }
  }
}

void KatDrbg::update(const std::uint8_t* provided_48) {
  std::uint8_t temp[48];
  for (int block = 0; block < 3; ++block) {
    increment_v();
    aes256_ecb(key_.data(), v_.data(), temp + 16 * block);
  }
  if (provided_48 != nullptr) {
    for (int i = 0; i < 48; ++i) {
      temp[i] = static_cast<std::uint8_t>(temp[i] ^ provided_48[i]);
    }
  }
  std::memcpy(key_.data(), temp, 32);
  std::memcpy(v_.data(), temp + 32, 16);
  smaug::secure_clear(temp, sizeof(temp));
}

void KatDrbg::fill(std::span<std::uint8_t> out) {
  std::size_t offset = 0;
  std::size_t remaining = out.size();
  while (remaining > 0) {
    increment_v();
    std::uint8_t block[16];
    aes256_ecb(key_.data(), v_.data(), block);
    const std::size_t take = remaining > 16 ? 16 : remaining;
    std::memcpy(out.data() + offset, block, take);
    offset += take;
    remaining -= take;
    smaug::secure_clear(block, sizeof(block));
  }
  update(nullptr);
}

}  // namespace smaug::crypto
