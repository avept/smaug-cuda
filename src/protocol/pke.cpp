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

Status pke_keygen_batch(Level level, Backend backend, const std::vector<std::array<std::uint8_t, 32>>& seeds,
                        std::vector<std::vector<std::uint8_t>>& public_keys,
                        std::vector<std::vector<std::uint8_t>>& secret_keys) {
  const Parameters params = parameters_for(level);
  const std::size_t jobs = seeds.size();
  public_keys.assign(jobs, {});
  secret_keys.assign(jobs, {});
  if (jobs == 0) {
    return Status::success();
  }
  std::vector<PolyQ> matrices;
  std::vector<SparsePoly> secrets;
  std::vector<PolyQ> errors;
  std::vector<std::array<std::uint8_t, 32>> rhos(jobs);
  matrices.reserve(jobs * params.rank * params.rank);
  secrets.reserve(jobs * params.rank);
  errors.reserve(jobs * params.rank);
  for (std::size_t job = 0; job < jobs; ++job) {
    const std::array<std::uint8_t, 64> master =
        expand_master_seed(std::span<const std::uint8_t, 32>(seeds[job].data(), 32));
    rhos[job] = derive_matrix_seed(master);
    const std::vector<PolyQ> matrix = expand_a(rhos[job], params.rank);
    matrices.insert(matrices.end(), matrix.begin(), matrix.end());
    const SparsePoly secret_poly = sample_secret_polynomial(master, params.secret_weight);
    secrets.insert(secrets.end(), params.rank, secret_poly);
    const std::vector<PolyQ> noise = sample_noise_vector(master, params.rank);
    errors.insert(errors.end(), noise.begin(), noise.end());
  }
  std::vector<PolyQ> products;
  const Status status = matvec_q_batch(backend, matrices, secrets, jobs, params.rank, products, compat::kKeygenTranspose);
  if (!status.ok()) {
    return status;
  }
  for (std::size_t job = 0; job < jobs; ++job) {
    std::vector<PolyQ> public_vector(params.rank);
    for (std::size_t row = 0; row < params.rank; ++row) {
      public_vector[row] = poly_add(poly_neg(products[job * params.rank + row]), errors[job * params.rank + row]);
    }
    public_keys[job].assign(params.public_key_bytes, 0);
    std::memcpy(public_keys[job].data(), rhos[job].data(), 32);
    pack_rq_vector(public_vector, std::span<std::uint8_t>(public_keys[job].data() + 32, params.rank * kRqBytes));
    secret_keys[job].assign(params.pke_secret_bytes, 0);
    std::vector<SparsePoly> job_secret(secrets.begin() + static_cast<std::ptrdiff_t>(job * params.rank),
                                       secrets.begin() + static_cast<std::ptrdiff_t>((job + 1) * params.rank));
    pack_sparse_vector(job_secret, secret_keys[job]);
  }
  return Status::success();
}

Status pke_encrypt_batch(const std::vector<PublicKey>& public_keys, const std::vector<Message>& messages,
                         Backend backend, const std::vector<std::array<std::uint8_t, 32>>& seeds,
                         std::vector<Ciphertext>& ciphertexts) {
  if (public_keys.size() != messages.size() || public_keys.size() != seeds.size()) {
    return Status::failure(Errc::InvalidArgument, "encryption batch lengths differ");
  }
  ciphertexts.assign(public_keys.size(), {});
  if (public_keys.empty()) {
    return Status::success();
  }
  const Level level = public_keys.front().level;
  const Parameters params = parameters_for(level);
  for (const PublicKey& key : public_keys) {
    if (key.level != level || key.bytes.size() != params.public_key_bytes) {
      return Status::failure(Errc::InvalidArgument, "batch parameter sets differ");
    }
  }
  const std::size_t jobs = public_keys.size();
  std::vector<PolyQ> matrices;
  std::vector<PolyQ> publics;
  std::vector<SparsePoly> ephemerals;
  matrices.reserve(jobs * params.rank * params.rank);
  publics.reserve(jobs * params.rank);
  ephemerals.reserve(jobs * params.rank);
  for (std::size_t job = 0; job < jobs; ++job) {
    const auto rho = std::span<const std::uint8_t, 32>(public_keys[job].bytes.data(), 32);
    const std::vector<PolyQ> matrix = expand_a(rho, params.rank);
    matrices.insert(matrices.end(), matrix.begin(), matrix.end());
    const std::vector<PolyQ> public_vector = unpack_rq_vector(
        std::span<const std::uint8_t>(public_keys[job].bytes.data() + 32, params.rank * kRqBytes), params.rank);
    publics.insert(publics.end(), public_vector.begin(), public_vector.end());
    const std::vector<SparsePoly> ephemeral = sample_ephemeral_vector(
        std::span<const std::uint8_t, 32>(seeds[job].data(), 32), public_keys[job].bytes, params.rank,
        params.ephemeral_weight);
    ephemerals.insert(ephemerals.end(), ephemeral.begin(), ephemeral.end());
  }
  std::vector<PolyQ> products;
  const Status mat_status =
      matvec_q_batch(backend, matrices, ephemerals, jobs, params.rank, products, compat::kEncryptTranspose);
  if (!mat_status.ok()) {
    return mat_status;
  }
  std::vector<PolyP> c1;
  const Status round_status = round_polynomials_q(backend, products, c1);
  if (!round_status.ok()) {
    return round_status;
  }
  std::vector<PolyQ> correlations;
  const Status inner_status = inner_q_batch(backend, publics, ephemerals, jobs, params.rank, correlations);
  if (!inner_status.ok()) {
    return inner_status;
  }
  std::vector<PolyQ> embedded(jobs);
  for (std::size_t job = 0; job < jobs; ++job) {
    embedded[job] = poly_add(correlations[job], message_to_rq(messages[job].bytes.data()));
  }
  std::vector<PolyP> c2;
  const Status c2_status = round_polynomials_q(backend, embedded, c2);
  if (!c2_status.ok()) {
    return c2_status;
  }
  for (std::size_t job = 0; job < jobs; ++job) {
    ciphertexts[job].level = level;
    ciphertexts[job].bytes.assign(params.ciphertext_bytes, 0);
    std::vector<PolyP> job_c1(c1.begin() + static_cast<std::ptrdiff_t>(job * params.rank),
                              c1.begin() + static_cast<std::ptrdiff_t>((job + 1) * params.rank));
    pack_rp_vector(job_c1, std::span<std::uint8_t>(ciphertexts[job].bytes.data(), params.rank * kRpBytes));
    pack_rp(c2[job], std::span<std::uint8_t>(ciphertexts[job].bytes.data() + params.rank * kRpBytes, kRpBytes));
  }
  return Status::success();
}

Status pke_decrypt_batch(const std::vector<SecretKey>& secret_keys, const std::vector<Ciphertext>& ciphertexts,
                         Backend backend, std::vector<Message>& messages) {
  if (secret_keys.size() != ciphertexts.size()) {
    return Status::failure(Errc::InvalidArgument, "decryption batch lengths differ");
  }
  messages.assign(secret_keys.size(), {});
  if (secret_keys.empty()) {
    return Status::success();
  }
  const Level level = ciphertexts.front().level;
  const Parameters params = parameters_for(level);
  std::vector<PolyP> c1_all;
  std::vector<PolyP> c2_all;
  std::vector<SparsePoly> secrets;
  c1_all.reserve(secret_keys.size() * params.rank);
  c2_all.reserve(secret_keys.size());
  secrets.reserve(secret_keys.size() * params.rank);
  for (std::size_t job = 0; job < secret_keys.size(); ++job) {
    if (ciphertexts[job].level != level || secret_keys[job].level != level ||
        ciphertexts[job].bytes.size() != params.ciphertext_bytes ||
        (secret_keys[job].bytes.size() != params.kem_secret_bytes &&
         secret_keys[job].bytes.size() != params.pke_secret_bytes)) {
      return Status::failure(Errc::InvalidArgument, "batch parameter sets differ");
    }
    std::vector<SparsePoly> secret;
    const Status unpacked = unpack_sparse_vector(
        std::span<const std::uint8_t>(secret_keys[job].bytes.data(), params.pke_secret_bytes), params.rank,
        params.secret_weight, secret);
    if (!unpacked.ok()) {
      return unpacked;
    }
    secrets.insert(secrets.end(), secret.begin(), secret.end());
    const std::vector<PolyP> c1 = unpack_rp_vector(
        std::span<const std::uint8_t>(ciphertexts[job].bytes.data(), params.rank * kRpBytes), params.rank);
    c1_all.insert(c1_all.end(), c1.begin(), c1.end());
    c2_all.push_back(unpack_rp(
        std::span<const std::uint8_t>(ciphertexts[job].bytes.data() + params.rank * kRpBytes, kRpBytes)));
  }
  std::vector<PolyP> correlations;
  const Status status = inner_p_batch(backend, c1_all, secrets, secret_keys.size(), params.rank, correlations);
  if (!status.ok()) {
    return status;
  }
  std::vector<PolyP> summed(secret_keys.size());
  for (std::size_t job = 0; job < secret_keys.size(); ++job) {
    summed[job] = poly_add(c2_all[job], correlations[job]);
  }
  std::vector<PolyT> decoded;
  const Status round_status = round_polynomials_p(backend, summed, decoded);
  if (!round_status.ok()) {
    return round_status;
  }
  for (std::size_t job = 0; job < secret_keys.size(); ++job) {
    poly_t_to_message(decoded[job], messages[job].bytes.data());
  }
  return Status::success();
}

std::array<std::uint8_t, 32> derive_encryption_seed(const Message& message,
                                                   std::span<const std::uint8_t> public_key) {
  // The encapsulation message is the PKE randomness. H(pk) is mixed in inside encryption.
  (void)public_key;
  return message.bytes;
}

}  // namespace smaug
