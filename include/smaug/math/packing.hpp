#pragma once

#include "smaug/error.hpp"
#include "smaug/level.hpp"
#include "smaug/math/poly.hpp"
#include "smaug/math/sparse.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace smaug {

// Four 10-bit coefficients become five bytes: the low 8 bits of each coefficient,
// then the high 2 bits packed into the fifth byte as coeff0 in bits 0-1 through
// coeff3 in bits 6-7.
inline void pack_rq(const PolyQ& poly, std::span<std::uint8_t> out) {
  for (std::size_t group = 0; group < kDegree / 4; ++group) {
    const std::uint16_t a = poly.coeffs[4 * group];
    const std::uint16_t b = poly.coeffs[4 * group + 1];
    const std::uint16_t c = poly.coeffs[4 * group + 2];
    const std::uint16_t d = poly.coeffs[4 * group + 3];
    const std::size_t offset = 5 * group;
    out[offset] = static_cast<std::uint8_t>(a & 0xFFu);
    out[offset + 1] = static_cast<std::uint8_t>(b & 0xFFu);
    out[offset + 2] = static_cast<std::uint8_t>(c & 0xFFu);
    out[offset + 3] = static_cast<std::uint8_t>(d & 0xFFu);
    out[offset + 4] = static_cast<std::uint8_t>(((a >> 8) & 0x3u) | (((b >> 8) & 0x3u) << 2) |
                                                (((c >> 8) & 0x3u) << 4) | (((d >> 8) & 0x3u) << 6));
  }
}

inline PolyQ unpack_rq(std::span<const std::uint8_t> bytes) {
  PolyQ poly;
  for (std::size_t group = 0; group < kDegree / 4; ++group) {
    const std::size_t offset = 5 * group;
    const unsigned hi = bytes[offset + 4];
    poly.coeffs[4 * group] =
        static_cast<std::uint16_t>(bytes[offset] | ((hi & 0x3u) << 8));
    poly.coeffs[4 * group + 1] =
        static_cast<std::uint16_t>(bytes[offset + 1] | (((hi >> 2) & 0x3u) << 8));
    poly.coeffs[4 * group + 2] =
        static_cast<std::uint16_t>(bytes[offset + 2] | (((hi >> 4) & 0x3u) << 8));
    poly.coeffs[4 * group + 3] =
        static_cast<std::uint16_t>(bytes[offset + 3] | (((hi >> 6) & 0x3u) << 8));
  }
  return poly;
}

inline void pack_rp(const PolyP& poly, std::span<std::uint8_t> out) {
  for (std::size_t i = 0; i < kDegree; ++i) {
    out[i] = static_cast<std::uint8_t>(poly.coeffs[i] & 0xFFu);
  }
}

inline PolyP unpack_rp(std::span<const std::uint8_t> bytes) {
  PolyP poly;
  for (std::size_t i = 0; i < kDegree; ++i) {
    poly.coeffs[i] = bytes[i];
  }
  return poly;
}

inline void pack_rq_vector(const std::vector<PolyQ>& polys, std::span<std::uint8_t> out) {
  for (std::size_t i = 0; i < polys.size(); ++i) {
    pack_rq(polys[i], out.subspan(i * kRqBytes, kRqBytes));
  }
}

inline std::vector<PolyQ> unpack_rq_vector(std::span<const std::uint8_t> bytes, std::size_t count) {
  std::vector<PolyQ> polys(count);
  for (std::size_t i = 0; i < count; ++i) {
    polys[i] = unpack_rq(bytes.subspan(i * kRqBytes, kRqBytes));
  }
  return polys;
}

inline void pack_rp_vector(const std::vector<PolyP>& polys, std::span<std::uint8_t> out) {
  for (std::size_t i = 0; i < polys.size(); ++i) {
    pack_rp(polys[i], out.subspan(i * kRpBytes, kRpBytes));
  }
}

inline std::vector<PolyP> unpack_rp_vector(std::span<const std::uint8_t> bytes, std::size_t count) {
  std::vector<PolyP> polys(count);
  for (std::size_t i = 0; i < count; ++i) {
    polys[i] = unpack_rp(bytes.subspan(i * kRpBytes, kRpBytes));
  }
  return polys;
}

// Layout: (index block of length weight) repeated rank times, then rank neg_start bytes.
inline void pack_sparse_vector(const std::vector<SparsePoly>& polys, std::span<std::uint8_t> out) {
  const std::size_t rank = polys.size();
  const std::size_t weight = polys.empty() ? 0 : polys.front().weight;
  std::size_t cursor = 0;
  for (const SparsePoly& poly : polys) {
    for (std::size_t i = 0; i < weight; ++i) {
      out[cursor++] = poly.indices[i];
    }
  }
  for (const SparsePoly& poly : polys) {
    out[cursor++] = poly.neg_start;
  }
  (void)rank;
}

inline Status unpack_sparse_vector(std::span<const std::uint8_t> bytes, std::size_t rank,
                                   std::size_t weight, std::vector<SparsePoly>& out) {
  const std::size_t expected = weight * rank + rank;
  if (bytes.size() != expected || weight > SparsePoly::kMaxWeight || rank == 0) {
    return Status::failure(Errc::MalformedInput, "sparse secret has an unexpected length");
  }
  out.assign(rank, SparsePoly{});
  std::size_t cursor = 0;
  for (std::size_t poly_index = 0; poly_index < rank; ++poly_index) {
    SparsePoly poly;
    poly.weight = static_cast<std::uint8_t>(weight);
    for (std::size_t i = 0; i < weight; ++i) {
      poly.indices[i] = bytes[cursor++];
    }
    out[poly_index] = poly;
  }
  for (std::size_t poly_index = 0; poly_index < rank; ++poly_index) {
    out[poly_index].neg_start = bytes[cursor++];
    if (out[poly_index].neg_start > out[poly_index].weight) {
      return Status::failure(Errc::MalformedInput, "sparse neg_start exceeds the Hamming weight");
    }
    bool seen[kDegree] = {};
    for (std::uint8_t i = 0; i < out[poly_index].weight; ++i) {
      const std::uint8_t degree = out[poly_index].indices[i];
      if (seen[degree]) {
        return Status::failure(Errc::MalformedInput, "sparse secret repeats a degree");
      }
      seen[degree] = true;
    }
  }
  return Status::success();
}

}  // namespace smaug
