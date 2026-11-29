#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace smaug {

// Best-effort non-elidable wipe of secret bytes. Device-memory scrubbing is separate.
void secure_clear(void* data, std::size_t size);

inline void secure_clear(std::span<std::uint8_t> bytes) { secure_clear(bytes.data(), bytes.size()); }

}  // namespace smaug
