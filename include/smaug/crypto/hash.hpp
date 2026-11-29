#pragma once

#include <array>
#include <cstdint>
#include <span>

namespace smaug::crypto {

std::array<std::uint8_t, 32> sha256(std::span<const std::uint8_t> data);
std::array<std::uint8_t, 32> sha3_256(std::span<const std::uint8_t> data);
std::array<std::uint8_t, 64> sha3_512(std::span<const std::uint8_t> data);
void shake128(std::span<const std::uint8_t> data, std::span<std::uint8_t> out);
void shake256(std::span<const std::uint8_t> data, std::span<std::uint8_t> out);

}  // namespace smaug::crypto
