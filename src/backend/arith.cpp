#include "protocol/arith.hpp"

#include "smaug/math/rounding.hpp"
#include "smaug/profile.hpp"
#include "smaug/workspace.hpp"
#include "smaug/math/sparse.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <string>

namespace smaug {

#if defined(SMAUG_ENABLE_CUDA)
bool cuda_device_available();
Status round_polynomials_q_cuda(const std::vector<PolyQ>& input, std::vector<PolyP>& output);
Status round_polynomials_p_cuda(const std::vector<PolyP>& input, std::vector<PolyT>& output);
Status inner_q_batch_cuda(Backend backend, const std::vector<PolyQ>& polys, const std::vector<SparsePoly>& sparse,
                          std::size_t jobs, std::size_t rank, std::vector<PolyQ>& out);
Status inner_p_batch_cuda(Backend backend, const std::vector<PolyP>& polys, const std::vector<SparsePoly>& sparse,
                          std::size_t jobs, std::size_t rank, std::vector<PolyP>& out);
Status matvec_q_cuda(Backend backend, const std::vector<PolyQ>& matrix, const std::vector<SparsePoly>& vector,
                     std::vector<PolyQ>& out, bool transpose);
Status inner_p_cuda(Backend backend, const std::vector<PolyP>& vector, const std::vector<SparsePoly>& sparse,
                    PolyP& out);
Status inner_q_cuda(Backend backend, const std::vector<PolyQ>& vector, const std::vector<SparsePoly>& sparse,
                    PolyQ& out);
Status dense_poly_product_cuda(const PolyQ& left, const PolyQ& right, PolyQ& out);
Status matvec_q_batch_cuda(Backend backend, const std::vector<PolyQ>& matrices,
                           const std::vector<SparsePoly>& vectors, std::size_t jobs, std::size_t rank,
                           std::vector<PolyQ>& out, bool transpose);
#endif

namespace {

std::size_t g_test_chunk_jobs = 0;

Status check_shape(const std::vector<PolyQ>& matrix, const std::vector<SparsePoly>& vector) {
  const std::size_t rank = vector.size();
  if (rank != 2 && rank != 3 && rank != 5) {
    return Status::failure(Errc::InvalidArgument, "module rank must be 2, 3, or 5");
  }
  if (matrix.size() != rank * rank) {
    return Status::failure(Errc::InvalidArgument, "matrix shape does not match the module rank");
  }
  return Status::success();
}

std::size_t chunk_jobs(std::size_t jobs, std::size_t bytes_per_job) {
  constexpr std::size_t kGridLimit = 65535;
  constexpr std::size_t kMemoryBudget = 128ull * 1024ull * 1024ull;
  std::size_t limit = g_test_chunk_jobs == 0 ? 4096 : g_test_chunk_jobs;
  if (bytes_per_job > 0) {
    const std::size_t by_memory = std::max<std::size_t>(1, kMemoryBudget / bytes_per_job);
    limit = std::min(limit, by_memory);
  }
  limit = std::min(limit, kGridLimit);
  return std::min(jobs, std::max<std::size_t>(1, limit));
}

bool overflows(std::size_t a, std::size_t b) { return b != 0 && a > std::numeric_limits<std::size_t>::max() / b; }

}  // namespace

void set_test_batch_chunk_jobs(std::size_t jobs) { g_test_chunk_jobs = jobs; }

Status multiply_dense_by_ternary(Backend backend, const PolyQ& factor, const SparsePoly& ternary, PolyQ& out) {
  if (!backend_available(backend)) {
    return Status::failure(Errc::BackendUnavailable, std::string(backend_name(backend)));
  }
  if (backend == Backend::CpuDense) {
    out = poly_mul_schoolbook(factor, sparse_to_dense<kModulusQ>(ternary));
    return Status::success();
  }
  if (backend == Backend::CpuSparse) {
    out = poly_mul_sparse(factor, ternary);
    return Status::success();
  }
  std::vector<PolyQ> product;
  const Status status =
      matvec_q_batch(backend, std::vector<PolyQ>{factor}, std::vector<SparsePoly>{ternary}, 1, 1, product, false);
  if (!status.ok()) {
    return status;
  }
  if (product.size() != 1) {
    return Status::failure(Errc::CryptoFailure, "ternary product did not return one polynomial");
  }
  out = std::move(product.front());
  return Status::success();
}

Status multiply_dense_by_dense(Backend backend, const PolyQ& left, const PolyQ& right, PolyQ& out) {
  if (backend == Backend::CpuSparse || backend == Backend::CudaSparse) {
    return Status::failure(Errc::Unsupported, "dense-by-dense multiplication is not a sparse-backend workload");
  }
  if (!backend_available(backend)) {
    return Status::failure(Errc::BackendUnavailable, std::string(backend_name(backend)));
  }
  if (backend == Backend::CpuDense) {
    out = poly_mul_schoolbook(left, right);
    return Status::success();
  }
#if defined(SMAUG_ENABLE_CUDA)
  return dense_poly_product_cuda(left, right, out);
#else
  return Status::failure(Errc::BackendUnavailable, std::string(backend_name(backend)));
#endif
}

void last_device_times(double& h2d_ns, double& kernel_ns, double& d2h_ns) {
  if (ComputeWorkspace* workspace = current_workspace()) {
    const DeviceTiming timing = workspace->timing();
    h2d_ns = timing.h2d_ns;
    kernel_ns = timing.kernel_ns;
    d2h_ns = timing.d2h_ns;
    return;
  }
  h2d_ns = 0;
  kernel_ns = 0;
  d2h_ns = 0;
}

bool backend_available(Backend backend) {
  switch (backend) {
    case Backend::CpuDense:
    case Backend::CpuSparse:
      return true;
    case Backend::CudaDense:
    case Backend::CudaSparse:
#if defined(SMAUG_ENABLE_CUDA)
      return cuda_device_available();
#else
      return false;
#endif
  }
  return false;
}

Status round_polynomials_p(Backend backend, const std::vector<PolyP>& input, std::vector<PolyT>& output) {
  if (!backend_available(backend)) {
    return Status::failure(Errc::BackendUnavailable, std::string(backend_name(backend)));
  }
#if defined(SMAUG_ENABLE_CUDA)
  if (backend == Backend::CudaDense || backend == Backend::CudaSparse) {
    return round_polynomials_p_cuda(input, output);
  }
#endif
  output.resize(input.size());
  for (std::size_t i = 0; i < input.size(); ++i) {
    output[i] = round_p_to_t(input[i]);
  }
  return Status::success();
}

Status round_polynomials_q(Backend backend, const std::vector<PolyQ>& input, std::vector<PolyP>& output) {
  if (!backend_available(backend)) {
    return Status::failure(Errc::BackendUnavailable, std::string(backend_name(backend)));
  }
#if defined(SMAUG_ENABLE_CUDA)
  if (backend == Backend::CudaDense || backend == Backend::CudaSparse) {
    return round_polynomials_q_cuda(input, output);
  }
#endif
  output.resize(input.size());
  for (std::size_t i = 0; i < input.size(); ++i) {
    output[i] = round_q_to_p(input[i]);
  }
  return Status::success();
}

Status matvec_q(Backend backend, const std::vector<PolyQ>& matrix, const std::vector<SparsePoly>& vector,
                std::vector<PolyQ>& out, bool transpose) {
  if (!backend_available(backend)) {
    return Status::failure(Errc::BackendUnavailable, std::string(backend_name(backend)));
  }
  const Status shape = check_shape(matrix, vector);
  if (!shape.ok()) {
    return shape;
  }
  const std::size_t rank = vector.size();
  if (backend == Backend::CpuDense) {
    std::vector<PolyQ> dense(rank);
    for (std::size_t i = 0; i < rank; ++i) {
      dense[i] = sparse_to_dense<kModulusQ>(vector[i]);
    }
    matvec_dense<kModulusQ>(matrix, rank, dense, out, transpose);
    return Status::success();
  }
  if (backend == Backend::CpuSparse) {
    matvec_sparse<kModulusQ>(matrix, rank, vector, out, transpose);
    return Status::success();
  }
#if defined(SMAUG_ENABLE_CUDA)
  return matvec_q_cuda(backend, matrix, vector, out, transpose);
#else
  return Status::failure(Errc::BackendUnavailable, std::string(backend_name(backend)));
#endif
}

Status inner_p(Backend backend, const std::vector<PolyP>& vector, const std::vector<SparsePoly>& sparse,
               PolyP& out) {
  if (!backend_available(backend)) {
    return Status::failure(Errc::BackendUnavailable, std::string(backend_name(backend)));
  }
  if (vector.size() != sparse.size() || vector.empty()) {
    return Status::failure(Errc::InvalidArgument, "inner-product lengths differ");
  }
  if (backend == Backend::CpuDense) {
    PolyP acc;
    for (std::size_t i = 0; i < vector.size(); ++i) {
      acc = poly_add(acc, poly_mul_schoolbook(vector[i], sparse_to_dense<kModulusP>(sparse[i])));
    }
    out = acc;
    return Status::success();
  }
  if (backend == Backend::CpuSparse) {
    out = inner_sparse<kModulusP>(vector, sparse);
    return Status::success();
  }
#if defined(SMAUG_ENABLE_CUDA)
  return inner_p_cuda(backend, vector, sparse, out);
#else
  return Status::failure(Errc::BackendUnavailable, std::string(backend_name(backend)));
#endif
}

Status inner_q(Backend backend, const std::vector<PolyQ>& vector, const std::vector<SparsePoly>& sparse,
               PolyQ& out) {
  if (!backend_available(backend)) {
    return Status::failure(Errc::BackendUnavailable, std::string(backend_name(backend)));
  }
  if (vector.size() != sparse.size() || vector.empty()) {
    return Status::failure(Errc::InvalidArgument, "inner-product lengths differ");
  }
  if (backend == Backend::CpuDense) {
    PolyQ acc;
    for (std::size_t i = 0; i < vector.size(); ++i) {
      acc = poly_add(acc, poly_mul_schoolbook(vector[i], sparse_to_dense<kModulusQ>(sparse[i])));
    }
    out = acc;
    return Status::success();
  }
  if (backend == Backend::CpuSparse) {
    out = inner_sparse<kModulusQ>(vector, sparse);
    return Status::success();
  }
#if defined(SMAUG_ENABLE_CUDA)
  return inner_q_cuda(backend, vector, sparse, out);
#else
  return Status::failure(Errc::BackendUnavailable, std::string(backend_name(backend)));
#endif
}

Status matvec_q_batch_chunk(Backend backend, const std::vector<PolyQ>& matrices,
                            const std::vector<SparsePoly>& vectors, std::size_t jobs, std::size_t rank,
                            std::vector<PolyQ>& out, bool transpose) {
#if defined(SMAUG_ENABLE_CUDA)
  if (backend == Backend::CudaDense || backend == Backend::CudaSparse) {
    return matvec_q_batch_cuda(backend, matrices, vectors, jobs, rank, out, transpose);
  }
#endif
  out.resize(jobs * rank);
  for (std::size_t job = 0; job < jobs; ++job) {
    std::vector<PolyQ> matrix(matrices.begin() + static_cast<std::ptrdiff_t>(job * rank * rank),
                              matrices.begin() + static_cast<std::ptrdiff_t>((job + 1) * rank * rank));
    std::vector<SparsePoly> secret(vectors.begin() + static_cast<std::ptrdiff_t>(job * rank),
                                   vectors.begin() + static_cast<std::ptrdiff_t>((job + 1) * rank));
    std::vector<PolyQ> product;
    const Status status = matvec_q(backend, matrix, secret, product, transpose);
    if (!status.ok()) {
      return status;
    }
    for (std::size_t row = 0; row < rank; ++row) {
      out[job * rank + row] = std::move(product[row]);
    }
  }
  return Status::success();
}

Status matvec_q_batch(Backend backend, const std::vector<PolyQ>& matrices, const std::vector<SparsePoly>& vectors,
                      std::size_t jobs, std::size_t rank, std::vector<PolyQ>& out, bool transpose) {
  if (jobs == 0) {
    out.clear();
    return Status::success();
  }
  if (!backend_available(backend)) {
    return Status::failure(Errc::BackendUnavailable, std::string(backend_name(backend)));
  }
  if (rank == 0 || overflows(jobs, rank) || overflows(jobs, rank * rank)) {
    return Status::failure(Errc::AllocationFailure, "batch matrix size overflows");
  }
  if (matrices.size() != jobs * rank * rank || vectors.size() != jobs * rank) {
    return Status::failure(Errc::InvalidArgument, "batch matrix shape is inconsistent");
  }
  const std::size_t bytes_per_job = rank * rank * kDegree * sizeof(std::uint16_t);
  out.assign(jobs * rank, PolyQ{});
  for (std::size_t offset = 0; offset < jobs;) {
    const std::size_t count = chunk_jobs(jobs - offset, bytes_per_job);
    std::vector<PolyQ> matrix(matrices.begin() + static_cast<std::ptrdiff_t>(offset * rank * rank),
                              matrices.begin() + static_cast<std::ptrdiff_t>((offset + count) * rank * rank));
    std::vector<SparsePoly> secret(vectors.begin() + static_cast<std::ptrdiff_t>(offset * rank),
                                   vectors.begin() + static_cast<std::ptrdiff_t>((offset + count) * rank));
    std::vector<PolyQ> product;
    const Status status = matvec_q_batch_chunk(backend, matrix, secret, count, rank, product, transpose);
    if (!status.ok()) {
      return status;
    }
    for (std::size_t row = 0; row < product.size(); ++row) {
      out[offset * rank + row] = std::move(product[row]);
    }
    offset += count;
  }
  return Status::success();
}

Status inner_q_batch(Backend backend, const std::vector<PolyQ>& polys, const std::vector<SparsePoly>& sparse,
                     std::size_t jobs, std::size_t rank, std::vector<PolyQ>& out) {
  if (jobs == 0) {
    out.clear();
    return Status::success();
  }
  if (!backend_available(backend) ) {
    return Status::failure(Errc::BackendUnavailable, std::string(backend_name(backend)));
  }
  if (overflows(jobs, rank) || polys.size() != jobs * rank || sparse.size() != jobs * rank) {
    return Status::failure(Errc::InvalidArgument, "batch inner-product shape is inconsistent");
  }
  out.assign(jobs, PolyQ{});
  const std::size_t bytes_per_job = rank * kDegree * sizeof(std::uint16_t);
  for (std::size_t offset = 0; offset < jobs;) {
    const std::size_t count = chunk_jobs(jobs - offset, bytes_per_job);
    std::vector<PolyQ> slice_poly(polys.begin() + static_cast<std::ptrdiff_t>(offset * rank),
                                  polys.begin() + static_cast<std::ptrdiff_t>((offset + count) * rank));
    std::vector<SparsePoly> slice_secret(sparse.begin() + static_cast<std::ptrdiff_t>(offset * rank),
                                         sparse.begin() + static_cast<std::ptrdiff_t>((offset + count) * rank));
    std::vector<PolyQ> product;
#if defined(SMAUG_ENABLE_CUDA)
    if (backend == Backend::CudaDense || backend == Backend::CudaSparse) {
      const Status status = inner_q_batch_cuda(backend, slice_poly, slice_secret, count, rank, product);
      if (!status.ok()) {
        return status;
      }
    } else
#endif
    {
      product.resize(count);
      for (std::size_t job = 0; job < count; ++job) {
        std::vector<PolyQ> one(slice_poly.begin() + static_cast<std::ptrdiff_t>(job * rank),
                               slice_poly.begin() + static_cast<std::ptrdiff_t>((job + 1) * rank));
        std::vector<SparsePoly> sec(slice_secret.begin() + static_cast<std::ptrdiff_t>(job * rank),
                                    slice_secret.begin() + static_cast<std::ptrdiff_t>((job + 1) * rank));
        const Status status = inner_q(backend, one, sec, product[job]);
        if (!status.ok()) {
          return status;
        }
      }
    }
    for (std::size_t job = 0; job < count; ++job) {
      out[offset + job] = std::move(product[job]);
    }
    offset += count;
  }
  return Status::success();
}

Status inner_p_batch(Backend backend, const std::vector<PolyP>& polys, const std::vector<SparsePoly>& sparse,
                     std::size_t jobs, std::size_t rank, std::vector<PolyP>& out) {
  if (jobs == 0) {
    out.clear();
    return Status::success();
  }
  if (!backend_available(backend)) {
    return Status::failure(Errc::BackendUnavailable, std::string(backend_name(backend)));
  }
  if (overflows(jobs, rank) || polys.size() != jobs * rank || sparse.size() != jobs * rank) {
    return Status::failure(Errc::InvalidArgument, "batch inner-product shape is inconsistent");
  }
  out.assign(jobs, PolyP{});
  const std::size_t bytes_per_job = rank * kDegree * sizeof(std::uint16_t);
  for (std::size_t offset = 0; offset < jobs;) {
    const std::size_t count = chunk_jobs(jobs - offset, bytes_per_job);
    std::vector<PolyP> slice_poly(polys.begin() + static_cast<std::ptrdiff_t>(offset * rank),
                                  polys.begin() + static_cast<std::ptrdiff_t>((offset + count) * rank));
    std::vector<SparsePoly> slice_secret(sparse.begin() + static_cast<std::ptrdiff_t>(offset * rank),
                                         sparse.begin() + static_cast<std::ptrdiff_t>((offset + count) * rank));
    std::vector<PolyP> product;
#if defined(SMAUG_ENABLE_CUDA)
    if (backend == Backend::CudaDense || backend == Backend::CudaSparse) {
      const Status status = inner_p_batch_cuda(backend, slice_poly, slice_secret, count, rank, product);
      if (!status.ok()) {
        return status;
      }
    } else
#endif
    {
      product.resize(count);
      for (std::size_t job = 0; job < count; ++job) {
        std::vector<PolyP> one(slice_poly.begin() + static_cast<std::ptrdiff_t>(job * rank),
                               slice_poly.begin() + static_cast<std::ptrdiff_t>((job + 1) * rank));
        std::vector<SparsePoly> sec(slice_secret.begin() + static_cast<std::ptrdiff_t>(job * rank),
                                    slice_secret.begin() + static_cast<std::ptrdiff_t>((job + 1) * rank));
        const Status status = inner_p(backend, one, sec, product[job]);
        if (!status.ok()) {
          return status;
        }
      }
    }
    for (std::size_t job = 0; job < count; ++job) {
      out[offset + job] = std::move(product[job]);
    }
    offset += count;
  }
  return Status::success();
}

}  // namespace smaug
