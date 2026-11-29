#pragma once

#include "smaug/math/poly.hpp"
#include "smaug/math/sparse.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace smaug {

std::array<std::uint8_t, 64> expand_master_seed(std::span<const std::uint8_t, 32> seed);
std::array<std::uint8_t, 32> derive_matrix_seed(const std::array<std::uint8_t, 64>& master);
SparsePoly sample_hwt(std::span<const std::uint8_t> seed, std::size_t weight);
SparsePoly sample_secret_polynomial(const std::array<std::uint8_t, 64>& master, std::size_t weight);
std::vector<PolyQ> sample_noise_vector(const std::array<std::uint8_t, 64>& master, std::size_t rank);
std::vector<SparsePoly> sample_ephemeral_vector(std::span<const std::uint8_t, 32> delta,
                                               std::span<const std::uint8_t> public_key, std::size_t rank,
                                               std::size_t weight);
std::vector<PolyQ> sample_d1(std::span<const std::uint8_t> seed, std::size_t polynomials);
std::vector<PolyQ> expand_a(std::span<const std::uint8_t> rho, std::size_t rank);

}  // namespace smaug
