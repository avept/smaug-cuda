#include "smaug/secure.hpp"

namespace smaug {

void secure_clear(void* data, std::size_t size) {
  if (data == nullptr || size == 0) {
    return;
  }
  volatile unsigned char* bytes = static_cast<volatile unsigned char*>(data);
  for (std::size_t i = 0; i < size; ++i) {
    bytes[i] = 0;
  }
  asm volatile("" ::: "memory");
}

}  // namespace smaug
