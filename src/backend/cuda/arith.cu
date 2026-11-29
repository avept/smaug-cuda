#include "protocol/arith.hpp"

#include "smaug/math/mod.hpp"
#include "smaug/math/rounding.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace smaug {
namespace {

void throw_cuda(cudaError_t error, const char* what) {
  if (error == cudaSuccess) {
    return;
  }
  throw CryptoFailure(std::string(what) + ": " + cudaGetErrorString(error));
}

class DeviceBuffer {
 public:
  explicit DeviceBuffer(std::size_t bytes) : bytes_(bytes) {
    if (bytes_ == 0) {
      return;
    }
    throw_cuda(cudaMalloc(&ptr_, bytes_), "cudaMalloc");
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  ~DeviceBuffer() {
    if (ptr_ != nullptr) {
      cudaFree(ptr_);
    }
  }
  void* get() const { return ptr_; }
  void upload(const void* src, std::size_t bytes) {
    throw_cuda(cudaMemcpy(ptr_, src, bytes, cudaMemcpyHostToDevice), "cudaMemcpy host to device");
  }
  void download(void* dst, std::size_t bytes) const {
    throw_cuda(cudaMemcpy(dst, ptr_, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy device to host");
  }

 private:
  void* ptr_ = nullptr;
  std::size_t bytes_ = 0;
};

__device__ std::uint16_t normalize_device(std::int64_t value, int modulus) {
  std::int64_t residue = value % modulus;
  if (residue < 0) {
    residue += modulus;
  }
  return static_cast<std::uint16_t>(residue);
}

__global__ void sparse_matvec_kernel(const std::uint16_t* matrix, const std::uint8_t* indices,
                                     const std::uint8_t* neg_start, std::uint16_t* out, int rank, int weight,
                                     int transpose, int modulus, int jobs) {
  const int coef = static_cast<int>(threadIdx.x);
  const int row = static_cast<int>(blockIdx.x);
  const int job = static_cast<int>(blockIdx.y);
  if (coef >= 256 || row >= rank || job >= jobs) {
    return;
  }
  const std::uint16_t* job_matrix = matrix + static_cast<std::size_t>(job) * rank * rank * 256;
  std::int64_t acc = 0;
  for (int col = 0; col < rank; ++col) {
    const int src_row = transpose ? col : row;
    const int src_col = transpose ? row : col;
    const std::uint16_t* poly = job_matrix + (static_cast<std::size_t>(src_row) * rank + src_col) * 256;
    const std::uint8_t* idx = indices + (static_cast<std::size_t>(job) * rank + col) * weight;
    const int neg = neg_start[job * rank + col];
    for (int term = 0; term < weight; ++term) {
      const int sign = term < neg ? 1 : -1;
      const int shift = idx[term];
      const int direct = coef - shift;
      if (direct >= 0) {
        acc += static_cast<std::int64_t>(sign) * poly[direct];
      }
      const int wrapped = coef + 256 - shift;
      if (wrapped < 256) {
        acc -= static_cast<std::int64_t>(sign) * poly[wrapped];
      }
    }
  }
  out[(static_cast<std::size_t>(job) * rank + row) * 256 + coef] = normalize_device(acc, modulus);
}

__global__ void dense_matvec_kernel(const std::uint16_t* matrix, const std::uint16_t* dense_secret,
                                    std::uint16_t* out, int rank, int transpose, int modulus, int jobs) {
  const int coef = static_cast<int>(threadIdx.x);
  const int row = static_cast<int>(blockIdx.x);
  const int job = static_cast<int>(blockIdx.y);
  if (coef >= 256 || row >= rank || job >= jobs) {
    return;
  }
  const std::uint16_t* job_matrix = matrix + static_cast<std::size_t>(job) * rank * rank * 256;
  const std::uint16_t* job_secret = dense_secret + static_cast<std::size_t>(job) * rank * 256;
  std::int64_t acc = 0;
  for (int col = 0; col < rank; ++col) {
    const int src_row = transpose ? col : row;
    const int src_col = transpose ? row : col;
    const std::uint16_t* lhs = job_matrix + (static_cast<std::size_t>(src_row) * rank + src_col) * 256;
    const std::uint16_t* rhs = job_secret + static_cast<std::size_t>(col) * 256;
    for (int i = 0; i <= coef; ++i) {
      acc += static_cast<std::int64_t>(lhs[i]) * rhs[coef - i];
    }
    for (int i = coef + 1; i < 256; ++i) {
      acc -= static_cast<std::int64_t>(lhs[i]) * rhs[256 + coef - i];
    }
  }
  out[(static_cast<std::size_t>(job) * rank + row) * 256 + coef] = normalize_device(acc, modulus);
}

__global__ void sparse_inner_kernel(const std::uint16_t* polys, const std::uint8_t* indices,
                                    const std::uint8_t* neg_start, std::uint16_t* out, int rank, int weight,
                                    int modulus) {
  const int coef = static_cast<int>(threadIdx.x);
  if (coef >= 256) {
    return;
  }
  std::int64_t acc = 0;
  for (int col = 0; col < rank; ++col) {
    const std::uint16_t* poly = polys + static_cast<std::size_t>(col) * 256;
    const std::uint8_t* idx = indices + static_cast<std::size_t>(col) * weight;
    const int neg = neg_start[col];
    for (int term = 0; term < weight; ++term) {
      const int sign = term < neg ? 1 : -1;
      const int shift = idx[term];
      const int direct = coef - shift;
      if (direct >= 0) {
        acc += static_cast<std::int64_t>(sign) * poly[direct];
      }
      const int wrapped = coef + 256 - shift;
      if (wrapped < 256) {
        acc -= static_cast<std::int64_t>(sign) * poly[wrapped];
      }
    }
  }
  out[coef] = normalize_device(acc, modulus);
}

__global__ void dense_inner_kernel(const std::uint16_t* polys, const std::uint16_t* dense_secret, std::uint16_t* out,
                                   int rank, int modulus) {
  const int coef = static_cast<int>(threadIdx.x);
  if (coef >= 256) {
    return;
  }
  std::int64_t acc = 0;
  for (int col = 0; col < rank; ++col) {
    const std::uint16_t* lhs = polys + static_cast<std::size_t>(col) * 256;
    const std::uint16_t* rhs = dense_secret + static_cast<std::size_t>(col) * 256;
    for (int i = 0; i <= coef; ++i) {
      acc += static_cast<std::int64_t>(lhs[i]) * rhs[coef - i];
    }
    for (int i = coef + 1; i < 256; ++i) {
      acc -= static_cast<std::int64_t>(lhs[i]) * rhs[256 + coef - i];
    }
  }
  out[coef] = normalize_device(acc, modulus);
}

__global__ void round_q_to_p_kernel(const std::uint16_t* in, std::uint16_t* out, int count) {
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= count) {
    return;
  }
  out[index] = static_cast<std::uint16_t>(((static_cast<unsigned>(in[index]) + 2u) >> 2) & 0xFFu);
}

struct PackedSecret {
  std::vector<std::uint8_t> indices;
  std::vector<std::uint8_t> neg_start;
  std::vector<std::uint16_t> dense;
  int weight = 0;
};

PackedSecret pack_secrets(const std::vector<SparsePoly>& secrets) {
  PackedSecret packed;
  packed.weight = secrets.empty() ? 0 : static_cast<int>(secrets.front().weight);
  packed.indices.resize(secrets.size() * static_cast<std::size_t>(packed.weight));
  packed.neg_start.resize(secrets.size());
  packed.dense.resize(secrets.size() * kDegree);
  for (std::size_t i = 0; i < secrets.size(); ++i) {
    packed.neg_start[i] = secrets[i].neg_start;
    for (int term = 0; term < packed.weight; ++term) {
      packed.indices[i * static_cast<std::size_t>(packed.weight) + static_cast<std::size_t>(term)] =
          secrets[i].indices[static_cast<std::size_t>(term)];
    }
    const PolyQ dense = sparse_to_dense<kModulusQ>(secrets[i]);
    for (std::size_t coef = 0; coef < kDegree; ++coef) {
      packed.dense[i * kDegree + coef] = dense.coeffs[coef];
    }
  }
  return packed;
}

std::vector<std::uint16_t> flatten_matrix(const std::vector<PolyQ>& matrices) {
  std::vector<std::uint16_t> flat(matrices.size() * kDegree);
  for (std::size_t i = 0; i < matrices.size(); ++i) {
    for (std::size_t coef = 0; coef < kDegree; ++coef) {
      flat[i * kDegree + coef] = matrices[i].coeffs[coef];
    }
  }
  return flat;
}

struct DeviceTimes {
  double h2d_ns = 0;
  double kernel_ns = 0;
  double d2h_ns = 0;
};

DeviceTimes g_device_times;

float event_ms(cudaEvent_t start, cudaEvent_t stop) {
  float milliseconds = 0;
  throw_cuda(cudaEventElapsedTime(&milliseconds, start, stop), "cudaEventElapsedTime");
  return milliseconds;
}

void launch_matvec(Backend backend, const std::vector<std::uint16_t>& matrix, const PackedSecret& secret, int jobs,
                   int rank, int transpose, std::uint16_t* device_out) {
  DeviceBuffer matrix_buf(matrix.size() * sizeof(std::uint16_t));
  DeviceBuffer index_buf(secret.indices.size());
  DeviceBuffer neg_buf(secret.neg_start.size());
  DeviceBuffer dense_buf(secret.dense.size() * sizeof(std::uint16_t));
  cudaEvent_t start{};
  cudaEvent_t mid{};
  cudaEvent_t stop{};
  throw_cuda(cudaEventCreate(&start), "cudaEventCreate");
  throw_cuda(cudaEventCreate(&mid), "cudaEventCreate");
  throw_cuda(cudaEventCreate(&stop), "cudaEventCreate");
  throw_cuda(cudaEventRecord(start), "cudaEventRecord");
  matrix_buf.upload(matrix.data(), matrix.size() * sizeof(std::uint16_t));
  if (!secret.indices.empty()) {
    index_buf.upload(secret.indices.data(), secret.indices.size());
    neg_buf.upload(secret.neg_start.data(), secret.neg_start.size());
    dense_buf.upload(secret.dense.data(), secret.dense.size() * sizeof(std::uint16_t));
  }
  throw_cuda(cudaEventRecord(mid), "cudaEventRecord");
  const dim3 grid(rank, jobs);
  if (backend == Backend::CudaSparse) {
    sparse_matvec_kernel<<<grid, 256>>>(static_cast<const std::uint16_t*>(matrix_buf.get()),
                                        static_cast<const std::uint8_t*>(index_buf.get()),
                                        static_cast<const std::uint8_t*>(neg_buf.get()), device_out, rank,
                                        secret.weight, transpose, kModulusQ, jobs);
  } else {
    dense_matvec_kernel<<<grid, 256>>>(static_cast<const std::uint16_t*>(matrix_buf.get()),
                                       static_cast<const std::uint16_t*>(dense_buf.get()), device_out, rank, transpose,
                                       kModulusQ, jobs);
  }
  throw_cuda(cudaGetLastError(), "matvec kernel launch");
  throw_cuda(cudaEventRecord(stop), "cudaEventRecord");
  throw_cuda(cudaEventSynchronize(stop), "cudaEventSynchronize");
  g_device_times.h2d_ns = static_cast<double>(event_ms(start, mid)) * 1.0e6;
  g_device_times.kernel_ns = static_cast<double>(event_ms(mid, stop)) * 1.0e6;
  cudaEventDestroy(start);
  cudaEventDestroy(mid);
  cudaEventDestroy(stop);
}

}  // namespace

Status matvec_q_batch_cuda(Backend backend, const std::vector<PolyQ>& matrices, const std::vector<SparsePoly>& vectors,
                           std::size_t jobs, std::size_t rank, std::vector<PolyQ>& out, bool transpose);

bool cuda_device_available() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) {
    return false;
  }
  return count > 0;
}

Status matvec_q_cuda(Backend backend, const std::vector<PolyQ>& matrix, const std::vector<SparsePoly>& vector,
                     std::vector<PolyQ>& out, bool transpose) {
  return matvec_q_batch_cuda(backend, matrix, vector, 1, vector.size(), out, transpose);
}

Status matvec_q_batch_cuda(Backend backend, const std::vector<PolyQ>& matrices, const std::vector<SparsePoly>& vectors,
                           std::size_t jobs, std::size_t rank, std::vector<PolyQ>& out, bool transpose) {
  try {
    if (jobs == 0) {
      out.clear();
      return Status::success();
    }
    const auto flat = flatten_matrix(matrices);
    const PackedSecret secret = pack_secrets(vectors);
    DeviceBuffer output(jobs * rank * kDegree * sizeof(std::uint16_t));
    launch_matvec(backend, flat, secret, static_cast<int>(jobs), static_cast<int>(rank), transpose ? 1 : 0,
                  static_cast<std::uint16_t*>(output.get()));
    std::vector<std::uint16_t> host(jobs * rank * kDegree);
    cudaEvent_t copy_start{};
    cudaEvent_t copy_stop{};
    throw_cuda(cudaEventCreate(&copy_start), "cudaEventCreate");
    throw_cuda(cudaEventCreate(&copy_stop), "cudaEventCreate");
    throw_cuda(cudaEventRecord(copy_start), "cudaEventRecord");
    output.download(host.data(), host.size() * sizeof(std::uint16_t));
    throw_cuda(cudaEventRecord(copy_stop), "cudaEventRecord");
    throw_cuda(cudaEventSynchronize(copy_stop), "cudaEventSynchronize");
    g_device_times.d2h_ns = static_cast<double>(event_ms(copy_start, copy_stop)) * 1.0e6;
    cudaEventDestroy(copy_start);
    cudaEventDestroy(copy_stop);
    out.resize(jobs * rank);
    for (std::size_t i = 0; i < out.size(); ++i) {
      for (std::size_t coef = 0; coef < kDegree; ++coef) {
        out[i].coeffs[coef] = host[i * kDegree + coef];
      }
    }
    return Status::success();
  } catch (const CryptoFailure& failure) {
    return Status::failure(Errc::CryptoFailure, failure.what());
  }
}

Status inner_q_cuda(Backend backend, const std::vector<PolyQ>& vector, const std::vector<SparsePoly>& sparse,
                    PolyQ& out) {
  try {
    const PackedSecret secret = pack_secrets(sparse);
    std::vector<std::uint16_t> flat(vector.size() * kDegree);
    for (std::size_t i = 0; i < vector.size(); ++i) {
      for (std::size_t coef = 0; coef < kDegree; ++coef) {
        flat[i * kDegree + coef] = vector[i].coeffs[coef];
      }
    }
    DeviceBuffer polys(flat.size() * sizeof(std::uint16_t));
    DeviceBuffer indices(secret.indices.size());
    DeviceBuffer neg(secret.neg_start.size());
    DeviceBuffer dense(secret.dense.size() * sizeof(std::uint16_t));
    DeviceBuffer result(kDegree * sizeof(std::uint16_t));
    polys.upload(flat.data(), flat.size() * sizeof(std::uint16_t));
    indices.upload(secret.indices.data(), secret.indices.size());
    neg.upload(secret.neg_start.data(), secret.neg_start.size());
    dense.upload(secret.dense.data(), secret.dense.size() * sizeof(std::uint16_t));
    if (backend == Backend::CudaSparse) {
      sparse_inner_kernel<<<1, 256>>>(static_cast<const std::uint16_t*>(polys.get()),
                                      static_cast<const std::uint8_t*>(indices.get()),
                                      static_cast<const std::uint8_t*>(neg.get()),
                                      static_cast<std::uint16_t*>(result.get()), static_cast<int>(vector.size()),
                                      secret.weight, kModulusQ);
    } else {
      dense_inner_kernel<<<1, 256>>>(static_cast<const std::uint16_t*>(polys.get()),
                                     static_cast<const std::uint16_t*>(dense.get()),
                                     static_cast<std::uint16_t*>(result.get()), static_cast<int>(vector.size()),
                                     kModulusQ);
    }
    throw_cuda(cudaGetLastError(), "inner kernel launch");
    throw_cuda(cudaDeviceSynchronize(), "inner synchronize");
    result.download(out.coeffs.data(), kDegree * sizeof(std::uint16_t));
    return Status::success();
  } catch (const CryptoFailure& failure) {
    return Status::failure(Errc::CryptoFailure, failure.what());
  }
}

Status inner_p_cuda(Backend backend, const std::vector<PolyP>& vector, const std::vector<SparsePoly>& sparse,
                    PolyP& out) {
  try {
    std::vector<PolyQ> lifted(vector.size());
    for (std::size_t i = 0; i < vector.size(); ++i) {
      lifted[i].coeffs = vector[i].coeffs;
    }
    const PackedSecret secret = pack_secrets(sparse);
    std::vector<std::uint16_t> dense_p(sparse.size() * kDegree);
    for (std::size_t i = 0; i < sparse.size(); ++i) {
      const PolyP dense = sparse_to_dense<kModulusP>(sparse[i]);
      for (std::size_t coef = 0; coef < kDegree; ++coef) {
        dense_p[i * kDegree + coef] = dense.coeffs[coef];
      }
    }
    std::vector<std::uint16_t> flat(lifted.size() * kDegree);
    for (std::size_t i = 0; i < lifted.size(); ++i) {
      for (std::size_t coef = 0; coef < kDegree; ++coef) {
        flat[i * kDegree + coef] = lifted[i].coeffs[coef];
      }
    }
    DeviceBuffer polys(flat.size() * sizeof(std::uint16_t));
    DeviceBuffer indices(secret.indices.size());
    DeviceBuffer neg(secret.neg_start.size());
    DeviceBuffer dense(dense_p.size() * sizeof(std::uint16_t));
    DeviceBuffer result(kDegree * sizeof(std::uint16_t));
    polys.upload(flat.data(), flat.size() * sizeof(std::uint16_t));
    indices.upload(secret.indices.data(), secret.indices.size());
    neg.upload(secret.neg_start.data(), secret.neg_start.size());
    dense.upload(dense_p.data(), dense_p.size() * sizeof(std::uint16_t));
    if (backend == Backend::CudaSparse) {
      sparse_inner_kernel<<<1, 256>>>(static_cast<const std::uint16_t*>(polys.get()),
                                      static_cast<const std::uint8_t*>(indices.get()),
                                      static_cast<const std::uint8_t*>(neg.get()),
                                      static_cast<std::uint16_t*>(result.get()), static_cast<int>(vector.size()),
                                      secret.weight, kModulusP);
    } else {
      dense_inner_kernel<<<1, 256>>>(static_cast<const std::uint16_t*>(polys.get()),
                                     static_cast<const std::uint16_t*>(dense.get()),
                                     static_cast<std::uint16_t*>(result.get()), static_cast<int>(vector.size()),
                                     kModulusP);
    }
    throw_cuda(cudaGetLastError(), "Rp inner kernel launch");
    throw_cuda(cudaDeviceSynchronize(), "Rp inner synchronize");
    result.download(out.coeffs.data(), kDegree * sizeof(std::uint16_t));
    return Status::success();
  } catch (const CryptoFailure& failure) {
    return Status::failure(Errc::CryptoFailure, failure.what());
  }
}

Status round_polynomials_q_cuda(const std::vector<PolyQ>& input, std::vector<PolyP>& output) {
  try {
    if (input.empty()) {
      output.clear();
      return Status::success();
    }
    std::vector<std::uint16_t> flat(input.size() * kDegree);
    for (std::size_t i = 0; i < input.size(); ++i) {
      for (std::size_t coef = 0; coef < kDegree; ++coef) {
        flat[i * kDegree + coef] = input[i].coeffs[coef];
      }
    }
    DeviceBuffer in_buf(flat.size() * sizeof(std::uint16_t));
    DeviceBuffer out_buf(flat.size() * sizeof(std::uint16_t));
    in_buf.upload(flat.data(), flat.size() * sizeof(std::uint16_t));
    const int threads = 256;
    const int blocks = static_cast<int>((flat.size() + threads - 1) / threads);
    round_q_to_p_kernel<<<blocks, threads>>>(static_cast<const std::uint16_t*>(in_buf.get()),
                                             static_cast<std::uint16_t*>(out_buf.get()),
                                             static_cast<int>(flat.size()));
    throw_cuda(cudaGetLastError(), "rounding kernel launch");
    throw_cuda(cudaDeviceSynchronize(), "rounding synchronize");
    out_buf.download(flat.data(), flat.size() * sizeof(std::uint16_t));
    output.resize(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
      for (std::size_t coef = 0; coef < kDegree; ++coef) {
        output[i].coeffs[coef] = flat[i * kDegree + coef];
      }
    }
    return Status::success();
  } catch (const CryptoFailure& failure) {
    return Status::failure(Errc::CryptoFailure, failure.what());
  }
}

void last_device_times_cuda(double& h2d_ns, double& kernel_ns, double& d2h_ns) {
  h2d_ns = g_device_times.h2d_ns;
  kernel_ns = g_device_times.kernel_ns;
  d2h_ns = g_device_times.d2h_ns;
}

}  // namespace smaug
