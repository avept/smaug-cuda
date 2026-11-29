#include "protocol/arith.hpp"

#include "smaug/profile.hpp"
#include "smaug/math/rounding.hpp"
#include "smaug/math/sparse.hpp"

#include <cstddef>
#include <string>

namespace smaug {

#if defined(SMAUG_ENABLE_CUDA)
bool cuda_device_available();
void last_device_times_cuda(double& h2d_ns, double& kernel_ns, double& d2h_ns);
Status round_polynomials_q_cuda(const std::vector<PolyQ>& input, std::vector<PolyP>& output);
Status matvec_q_cuda(Backend backend, const std::vector<PolyQ>& matrix, const std::vector<SparsePoly>& vector,
                     std::vector<PolyQ>& out, bool transpose);
Status inner_p_cuda(Backend backend, const std::vector<PolyP>& vector, const std::vector<SparsePoly>& sparse,
                    PolyP& out);
Status inner_q_cuda(Backend backend, const std::vector<PolyQ>& vector, const std::vector<SparsePoly>& sparse,
                    PolyQ& out);
Status matvec_q_batch_cuda(Backend backend, const std::vector<PolyQ>& matrices,
                           const std::vector<SparsePoly>& vectors, std::size_t jobs, std::size_t rank,
                           std::vector<PolyQ>& out, bool transpose);
#endif

namespace {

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

}  // namespace

void last_device_times(double& h2d_ns, double& kernel_ns, double& d2h_ns) {
#if defined(SMAUG_ENABLE_CUDA)
  last_device_times_cuda(h2d_ns, kernel_ns, d2h_ns);
#else
  h2d_ns = 0;
  kernel_ns = 0;
  d2h_ns = 0;
#endif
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

Status matvec_q_batch(Backend backend, const std::vector<PolyQ>& matrices,
                      const std::vector<SparsePoly>& vectors, std::size_t jobs, std::size_t rank,
                      std::vector<PolyQ>& out, bool transpose) {
  if (jobs == 0) {
    out.clear();
    return Status::success();
  }
  if (!backend_available(backend)) {
    return Status::failure(Errc::BackendUnavailable, std::string(backend_name(backend)));
  }
  if (matrices.size() != jobs * rank * rank || vectors.size() != jobs * rank) {
    return Status::failure(Errc::InvalidArgument, "batch matrix shape is inconsistent");
  }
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
      out[job * rank + row] = product[row];
    }
  }
  return Status::success();
}

}  // namespace smaug
