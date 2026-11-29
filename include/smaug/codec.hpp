#pragma once

#include "smaug/error.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace smaug {

std::string to_hex(std::span<const std::uint8_t> bytes);
Status from_hex(std::string_view hex, std::vector<std::uint8_t>& out);

}  // namespace smaug
