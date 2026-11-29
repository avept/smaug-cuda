#include "smaug/random.hpp"

#include "smaug/error.hpp"

#include <openssl/rand.h>

namespace smaug {

void SecureRandom::fill(std::span<std::uint8_t> out) {
  if (out.empty()) {
    return;
  }
  if (out.size() > static_cast<std::size_t>(0x7FFFFFFF)) {
    throw CryptoFailure("random request exceeds OpenSSL length limit");
  }
  if (RAND_bytes(out.data(), static_cast<int>(out.size())) != 1) {
    throw CryptoFailure("RAND_bytes failed");
  }
}

}  // namespace smaug
