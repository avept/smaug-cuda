#include "smaug/codec.hpp"

namespace smaug {
namespace {

int nibble(char ch) {
  if (ch >= '0' && ch <= '9') {
    return ch - '0';
  }
  if (ch >= 'a' && ch <= 'f') {
    return ch - 'a' + 10;
  }
  if (ch >= 'A' && ch <= 'F') {
    return ch - 'A' + 10;
  }
  return -1;
}

}  // namespace

std::string to_hex(std::span<const std::uint8_t> bytes) {
  static constexpr char kDigits[] = "0123456789ABCDEF";
  std::string out(bytes.size() * 2, '0');
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    out[2 * i] = kDigits[bytes[i] >> 4];
    out[2 * i + 1] = kDigits[bytes[i] & 0x0F];
  }
  return out;
}

Status from_hex(std::string_view hex, std::vector<std::uint8_t>& out) {
  if ((hex.size() % 2) != 0) {
    return Status::failure(Errc::MalformedInput, "hex length is odd");
  }
  out.resize(hex.size() / 2);
  for (std::size_t i = 0; i < out.size(); ++i) {
    const int hi = nibble(hex[2 * i]);
    const int lo = nibble(hex[2 * i + 1]);
    if (hi < 0 || lo < 0) {
      return Status::failure(Errc::MalformedInput, "hex digit is invalid");
    }
    out[i] = static_cast<std::uint8_t>((hi << 4) | lo);
  }
  return Status::success();
}

}  // namespace smaug
