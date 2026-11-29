#include "protocol/pke.hpp"

#include "protocol/arith.hpp"
#include "protocol/compat.hpp"
#include "protocol/sampling.hpp"

#include "smaug/crypto/hash.hpp"
#include "smaug/error.hpp"
#include "smaug/math/packing.hpp"
#include "smaug/math/rounding.hpp"
#include "smaug/secure.hpp"

#include <array>
#include <cstring>

namespace smaug {
namespace {

Status public_polynomial(Backend backend, const std::vector<PolyQ>& matrix,
                         const std::vector<SparsePoly>& secret, const std::vector<PolyQ>& error,
                         std::vector<PolyQ>& out) {
  std::vector<PolyQ> product;
  const Status status = matvec_q(backend, matrix, secret, product, compat::kKeygenTranspose);
  if (!status.ok()) {
    return status;
  }
  out.resize(product.size());
  for (std::size_t i = 0; i < product.size(); ++i) {
    out[i] = poly_add(poly_neg(product[i]), error[i]);
  }
  return Status::success();
}

}  // namespace

Status pke_keygen(Level level, Backend backend, std::span<const std::uint8_t, 32> seed,
                  std::vector<std::uint8_t>& public_key, std::vector<std::uint8_t>& secret_key) {
  const Parameters params = parameters_for(level);
  const std::array<std::uint8_t, 64> master = expand_master_seed(seed);
  const std::array<std::uint8_t, 32> rho = derive_matrix_seed(master);
  const std::vector<PolyQ> matrix = expand_a(rho, params.rank);
  const SparsePoly secret_poly = sample_secret_polynomial(master, params.secret_weight);
  const std::vector<SparsePoly> secret(params.rank, secret_poly);
  const std::vector<PolyQ> error = sample_noise_vector(master, params.rank);
  std::vector<PolyQ> public_vector;
  const Status status = public_polynomial(backend, matrix, secret, error, public_vector);
  if (!status.ok()) {
    return status;
  }
  public_key.assign(params.public_key_bytes, 0);
  std::memcpy(public_key.data(), rho.data(), 32);
  pack_rq_vector(public_vector, std::span<std::uint8_t>(public_key.data() + 32, params.rank * kRqBytes));
  secret_key.assign(params.pke_secret_bytes, 0);
  pack_sparse_vector(secret, secret_key);
  return Status::success();
}

Status pke_encrypt(const PublicKey& public_key, const Message& message, Backend backend,
                   std::span<const std::uint8_t, 32> seed, Ciphertext& ciphertext) {
  const Parameters params = parameters_for(public_key.level);
  if (public_key.bytes.size() != params.public_key_bytes) {
    return Status::failure(Errc::MalformedInput, "public key length does not match the parameter set");
  }
  const auto rho = std::span<const std::uint8_t, 32>(public_key.bytes.data(), 32);
  const std::vector<PolyQ> matrix = expand_a(rho, params.rank);
  const std::vector<PolyQ> public_vector =
      unpack_rq_vector(std::span<const std::uint8_t>(public_key.bytes.data() + 32, params.rank * kRqBytes),
                       params.rank);
  const std::vector<SparsePoly> ephemeral =
      sample_ephemeral_vector(seed, public_key.bytes, params.rank, params.ephemeral_weight);

  std::vector<PolyQ> product;
  const Status status = matvec_q(backend, matrix, ephemeral, product, compat::kEncryptTranspose);
  if (!status.ok()) {
    return status;
  }
  std::vector<PolyP> c1;
  const Status round_status = round_polynomials_q(backend, product, c1);
  if (!round_status.ok()) {
    return round_status;
  }
  PolyQ correlation;
  const Status inner_status = inner_q(backend, public_vector, ephemeral, correlation);
  if (!inner_status.ok()) {
    return inner_status;
  }
  // b^T r + (q/t) mu, then scale and round into R_p.
  std::vector<PolyP> rounded_c2;
  const Status c2_status =
      round_polynomials_q(backend, std::vector<PolyQ>{poly_add(correlation, message_to_rq(message.bytes.data()))},
                          rounded_c2);
  if (!c2_status.ok()) {
    return c2_status;
  }
  const PolyP c2 = rounded_c2.front();

  ciphertext.level = public_key.level;
  ciphertext.bytes.assign(params.ciphertext_bytes, 0);
  pack_rp_vector(c1, std::span<std::uint8_t>(ciphertext.bytes.data(), params.rank * kRpBytes));
  pack_rp(c2, std::span<std::uint8_t>(ciphertext.bytes.data() + params.rank * kRpBytes, kRpBytes));
  return Status::success();
}

Status pke_decrypt(const SecretKey& secret_key, const Ciphertext& ciphertext, Backend backend,
                   Message& message) {
  const Parameters params = parameters_for(ciphertext.level);
  if (ciphertext.bytes.size() != params.ciphertext_bytes) {
    return Status::failure(Errc::MalformedInput, "ciphertext length does not match the parameter set");
  }
  const bool kem_secret = secret_key.bytes.size() == params.kem_secret_bytes;
  const bool pke_secret = secret_key.bytes.size() == params.pke_secret_bytes;
  if (secret_key.level != ciphertext.level || (!kem_secret && !pke_secret)) {
    return Status::failure(Errc::MalformedInput, "secret key does not match the ciphertext parameter set");
  }
  std::vector<SparsePoly> secret;
  const Status unpacked = unpack_sparse_vector(
      std::span<const std::uint8_t>(secret_key.bytes.data(), params.pke_secret_bytes), params.rank,
      params.secret_weight, secret);
  if (!unpacked.ok()) {
    return unpacked;
  }
  const std::vector<PolyP> c1 =
      unpack_rp_vector(std::span<const std::uint8_t>(ciphertext.bytes.data(), params.rank * kRpBytes), params.rank);
  const PolyP c2 = unpack_rp(std::span<const std::uint8_t>(ciphertext.bytes.data() + params.rank * kRpBytes, kRpBytes));
  PolyP correlation;
  const Status status = inner_p(backend, c1, secret, correlation);
  if (!status.ok()) {
    return status;
  }
  const PolyT decoded = round_p_to_t(poly_add(c2, correlation));
  poly_t_to_message(decoded, message.bytes.data());
  return Status::success();
}

std::array<std::uint8_t, 32> derive_encryption_seed(const Message& message,
                                                   std::span<const std::uint8_t> public_key) {
  // The encapsulation message is the PKE randomness. H(pk) is mixed in inside encryption.
  (void)public_key;
  return message.bytes;
}

}  // namespace smaug
