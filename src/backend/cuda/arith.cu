#include "protocol/arith.hpp"

#include "smaug/math/mod.hpp"
#include "smaug/workspace.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace smaug {
namespace {

void check_cuda(cudaError_t error, const char* what) {
  if (error != cudaSuccess) {
    throw CryptoFailure(std::string(what) + ": " + cudaGetErrorString(error));
  }
}

struct ActiveDevice {
  ComputeWorkspace local;
  ComputeWorkspace& ws;
  ActiveDevice() : ws(current_workspace() != nullptr ? *current_workspace() : local) {}
};

cudaStream_t stream_of(ComputeWorkspace& ws) {
  return static_cast<cudaStream_t>(ws.cuda_stream_handle());
}

cudaEvent_t event_of(ComputeWorkspace& ws, int index) {
  return static_cast<cudaEvent_t>(ws.cuda_event_handle(index));
}

void upload(ComputeWorkspace& ws, void* dst, const void* src, std::size_t bytes) {
  if (bytes == 0) {
    return;
  }
  cudaStream_t stream = stream_of(ws);
  check_cuda(cudaEventRecord(event_of(ws, 0), stream), "cudaEventRecord");
  check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream), "cudaMemcpyAsync H2D");
  check_cuda(cudaEventRecord(event_of(ws, 1), stream), "cudaEventRecord");
  check_cuda(cudaEventSynchronize(event_of(ws, 1)), "cudaEventSynchronize");
  float milliseconds = 0;
  check_cuda(cudaEventElapsedTime(&milliseconds, event_of(ws, 0), event_of(ws, 1)), "cudaEventElapsedTime");
  ws.note_h2d_ns(static_cast<double>(milliseconds) * 1.0e6);
}

void download(ComputeWorkspace& ws, void* dst, const void* src, std::size_t bytes) {
  if (bytes == 0) {
    return;
  }
  cudaStream_t stream = stream_of(ws);
  check_cuda(cudaEventRecord(event_of(ws, 2), stream), "cudaEventRecord");
  check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync D2H");
  check_cuda(cudaEventRecord(event_of(ws, 3), stream), "cudaEventRecord");
  check_cuda(cudaEventSynchronize(event_of(ws, 3)), "cudaEventSynchronize");
  float milliseconds = 0;
  check_cuda(cudaEventElapsedTime(&milliseconds, event_of(ws, 2), event_of(ws, 3)), "cudaEventElapsedTime");
  ws.note_d2h_ns(static_cast<double>(milliseconds) * 1.0e6);
}

void finish_kernel(ComputeWorkspace& ws) {
  cudaStream_t stream = stream_of(ws);
  check_cuda(cudaEventRecord(event_of(ws, 1), stream), "cudaEventRecord");
  check_cuda(cudaEventSynchronize(event_of(ws, 1)), "cudaEventSynchronize");
  check_cuda(cudaGetLastError(), "CUDA kernel");
  float milliseconds = 0;
  check_cuda(cudaEventElapsedTime(&milliseconds, event_of(ws, 0), event_of(ws, 1)), "cudaEventElapsedTime");
  ws.note_kernel_ns(static_cast<double>(milliseconds) * 1.0e6);
}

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
  const std::uint16_t* job_matrix = matrix + (static_cast<std::size_t>(job) * rank * rank) * 256;
  std::int64_t acc = 0;
  for (int col = 0; col < rank; ++col) {
    const int src_row = transpose != 0 ? col : row;
    const int src_col = transpose != 0 ? row : col;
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
  const std::uint16_t* job_matrix = matrix + (static_cast<std::size_t>(job) * rank * rank) * 256;
  const std::uint16_t* job_secret = dense_secret + (static_cast<std::size_t>(job) * rank) * 256;
  std::int64_t acc = 0;
  for (int col = 0; col < rank; ++col) {
    const int src_row = transpose != 0 ? col : row;
    const int src_col = transpose != 0 ? row : col;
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
                                    int modulus, int jobs) {
  const int coef = static_cast<int>(threadIdx.x);
  const int job = static_cast<int>(blockIdx.x);
  if (coef >= 256 || job >= jobs) {
    return;
  }
  std::int64_t acc = 0;
  const std::uint16_t* job_polys = polys + (static_cast<std::size_t>(job) * rank) * 256;
  const std::uint8_t* job_idx = indices + (static_cast<std::size_t>(job) * rank) * weight;
  for (int col = 0; col < rank; ++col) {
    const std::uint16_t* poly = job_polys + static_cast<std::size_t>(col) * 256;
    const std::uint8_t* idx = job_idx + static_cast<std::size_t>(col) * weight;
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
  out[static_cast<std::size_t>(job) * 256 + coef] = normalize_device(acc, modulus);
}

__global__ void dense_inner_kernel(const std::uint16_t* polys, const std::uint16_t* dense_secret, std::uint16_t* out,
                                   int rank, int modulus, int jobs) {
  const int coef = static_cast<int>(threadIdx.x);
  const int job = static_cast<int>(blockIdx.x);
  if (coef >= 256 || job >= jobs) {
    return;
  }
  std::int64_t acc = 0;
  const std::uint16_t* job_polys = polys + (static_cast<std::size_t>(job) * rank) * 256;
  const std::uint16_t* job_secret = dense_secret + (static_cast<std::size_t>(job) * rank) * 256;
  for (int col = 0; col < rank; ++col) {
    const std::uint16_t* lhs = job_polys + static_cast<std::size_t>(col) * 256;
    const std::uint16_t* rhs = job_secret + static_cast<std::size_t>(col) * 256;
    for (int i = 0; i <= coef; ++i) {
      acc += static_cast<std::int64_t>(lhs[i]) * rhs[coef - i];
    }
    for (int i = coef + 1; i < 256; ++i) {
      acc -= static_cast<std::int64_t>(lhs[i]) * rhs[256 + coef - i];
    }
  }
  out[static_cast<std::size_t>(job) * 256 + coef] = normalize_device(acc, modulus);
}

__global__ void round_q_to_p_kernel(const std::uint16_t* in, std::uint16_t* out, int count) {
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= count) {
    return;
  }
  out[index] = static_cast<std::uint16_t>(((static_cast<unsigned>(in[index]) + 2u) >> 2) & 0xFFu);
}

__global__ void round_p_to_t_kernel(const std::uint16_t* in, std::uint16_t* out, int count) {
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= count) {
    return;
  }
  out[index] = static_cast<std::uint16_t>(((static_cast<unsigned>(in[index]) + 64u) >> 7) & 1u);
}

struct PackedSecret {
  std::vector<std::uint8_t> indices;
  std::vector<std::uint8_t> neg_start;
  std::vector<std::uint16_t> dense;
  int weight = 0;
  bool same_weight = true;
};

PackedSecret pack_secrets(const std::vector<SparsePoly>& secrets, std::uint16_t modulus, bool want_dense) {
  PackedSecret packed;
  if (secrets.empty()) {
    return packed;
  }
  packed.weight = static_cast<int>(secrets.front().weight);
  for (const SparsePoly& secret : secrets) {
    if (static_cast<int>(secret.weight) != packed.weight) {
      packed.same_weight = false;
      return packed;
    }
  }
  packed.indices.resize(secrets.size() * static_cast<std::size_t>(packed.weight));
  packed.neg_start.resize(secrets.size());
  if (want_dense) {
    packed.dense.resize(secrets.size() * kDegree);
  }
  for (std::size_t i = 0; i < secrets.size(); ++i) {
    packed.neg_start[i] = secrets[i].neg_start;
    for (int term = 0; term < packed.weight; ++term) {
      packed.indices[i * static_cast<std::size_t>(packed.weight) + static_cast<std::size_t>(term)] =
          secrets[i].indices[static_cast<std::size_t>(term)];
    }
    if (want_dense) {
      if (modulus == kModulusQ) {
        const PolyQ dense = sparse_to_dense<kModulusQ>(secrets[i]);
        for (std::size_t coef = 0; coef < kDegree; ++coef) {
          packed.dense[i * kDegree + coef] = dense.coeffs[coef];
        }
      } else {
        const PolyP dense = sparse_to_dense<kModulusP>(secrets[i]);
        for (std::size_t coef = 0; coef < kDegree; ++coef) {
          packed.dense[i * kDegree + coef] = dense.coeffs[coef];
        }
      }
    }
  }
  return packed;
}

std::vector<std::uint16_t> flatten(const std::vector<PolyQ>& polys) {
  std::vector<std::uint16_t> flat(polys.size() * kDegree);
  for (std::size_t i = 0; i < polys.size(); ++i) {
    for (std::size_t coef = 0; coef < kDegree; ++coef) {
      flat[i * kDegree + coef] = polys[i].coeffs[coef];
    }
  }
  return flat;
}

std::vector<std::uint16_t> flatten_p(const std::vector<PolyP>& polys) {
  std::vector<std::uint16_t> flat(polys.size() * kDegree);
  for (std::size_t i = 0; i < polys.size(); ++i) {
    for (std::size_t coef = 0; coef < kDegree; ++coef) {
      flat[i * kDegree + coef] = polys[i].coeffs[coef];
    }
  }
  return flat;
}

void store_polys(const std::vector<std::uint16_t>& flat, std::vector<PolyQ>& out) {
  out.resize(flat.size() / kDegree);
  for (std::size_t i = 0; i < out.size(); ++i) {
    for (std::size_t coef = 0; coef < kDegree; ++coef) {
      out[i].coeffs[coef] = flat[i * kDegree + coef];
    }
  }
}

void launch_round(ComputeWorkspace& ws, const std::uint16_t* in, std::uint16_t* out, int count, bool to_message) {
  check_cuda(cudaEventRecord(event_of(ws, 0), stream_of(ws)), "cudaEventRecord");
  const int threads = 256;
  const int blocks = (count + threads - 1) / threads;
  if (to_message) {
    round_p_to_t_kernel<<<blocks, threads, 0, stream_of(ws)>>>(in, out, count);
  } else {
    round_q_to_p_kernel<<<blocks, threads, 0, stream_of(ws)>>>(in, out, count);
  }
  finish_kernel(ws);
}

}  // namespace

bool cuda_device_available() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) {
    return false;
  }
  return count > 0;
}

Status matvec_q_batch_cuda(Backend backend, const std::vector<PolyQ>& matrices, const std::vector<SparsePoly>& vectors,
                           std::size_t jobs, std::size_t rank, std::vector<PolyQ>& out, bool transpose) {
  try {
    if (jobs == 0) {
      out.clear();
      return Status::success();
    }
    if (jobs > 65535) {
      return Status::failure(Errc::InvalidArgument, "CUDA batch chunk exceeds the grid limit");
    }
    const bool dense = backend == Backend::CudaDense;
    const PackedSecret secret = pack_secrets(vectors, kModulusQ, dense);
    if (!secret.same_weight) {
      return Status::failure(Errc::InvalidArgument, "sparse batch entries have different weights");
    }
    const auto flat = flatten(matrices);
    ActiveDevice device;
    ComputeWorkspace& ws = device.ws;
    void* matrix_ptr = ws.ensure_buffer(0, flat.size() * sizeof(std::uint16_t));
    upload(ws, matrix_ptr, flat.data(), flat.size() * sizeof(std::uint16_t));
    void* index_ptr = nullptr;
    void* neg_ptr = nullptr;
    void* dense_ptr = nullptr;
    if (dense) {
      dense_ptr = ws.ensure_buffer(3, secret.dense.size() * sizeof(std::uint16_t));
      upload(ws, dense_ptr, secret.dense.data(), secret.dense.size() * sizeof(std::uint16_t));
    } else {
      index_ptr = ws.ensure_buffer(1, secret.indices.size());
      neg_ptr = ws.ensure_buffer(2, secret.neg_start.size());
      upload(ws, index_ptr, secret.indices.data(), secret.indices.size());
      upload(ws, neg_ptr, secret.neg_start.data(), secret.neg_start.size());
    }
    void* output_ptr = ws.ensure_buffer(4, jobs * rank * kDegree * sizeof(std::uint16_t));
    const dim3 grid(static_cast<unsigned>(rank), static_cast<unsigned>(jobs));
    check_cuda(cudaEventRecord(event_of(ws, 0), stream_of(ws)), "cudaEventRecord");
    if (dense) {
      dense_matvec_kernel<<<grid, 256, 0, stream_of(ws)>>>(
          static_cast<const std::uint16_t*>(matrix_ptr), static_cast<const std::uint16_t*>(dense_ptr),
          static_cast<std::uint16_t*>(output_ptr), static_cast<int>(rank), transpose ? 1 : 0, kModulusQ,
          static_cast<int>(jobs));
    } else {
      sparse_matvec_kernel<<<grid, 256, 0, stream_of(ws)>>>(
          static_cast<const std::uint16_t*>(matrix_ptr), static_cast<const std::uint8_t*>(index_ptr),
          static_cast<const std::uint8_t*>(neg_ptr), static_cast<std::uint16_t*>(output_ptr), static_cast<int>(rank),
          secret.weight, transpose ? 1 : 0, kModulusQ, static_cast<int>(jobs));
    }
    finish_kernel(ws);
    std::vector<std::uint16_t> host(jobs * rank * kDegree);
    download(ws, host.data(), output_ptr, host.size() * sizeof(std::uint16_t));
    store_polys(host, out);
    return Status::success();
  } catch (const CryptoFailure& failure) {
    return Status::failure(Errc::CryptoFailure, failure.what());
  }
}

Status matvec_q_cuda(Backend backend, const std::vector<PolyQ>& matrix, const std::vector<SparsePoly>& vector,
                     std::vector<PolyQ>& out, bool transpose) {
  return matvec_q_batch_cuda(backend, matrix, vector, 1, vector.size(), out, transpose);
}

Status inner_q_batch_cuda(Backend backend, const std::vector<PolyQ>& polys, const std::vector<SparsePoly>& sparse,
                          std::size_t jobs, std::size_t rank, std::vector<PolyQ>& out) {
  try {
    const bool dense = backend == Backend::CudaDense;
    const PackedSecret secret = pack_secrets(sparse, kModulusQ, dense);
    if (!secret.same_weight) {
      return Status::failure(Errc::InvalidArgument, "sparse batch entries have different weights");
    }
    const auto flat = flatten(polys);
    ActiveDevice device;
    ComputeWorkspace& ws = device.ws;
    void* poly_ptr = ws.ensure_buffer(0, flat.size() * sizeof(std::uint16_t));
    upload(ws, poly_ptr, flat.data(), flat.size() * sizeof(std::uint16_t));
    void* index_ptr = nullptr;
    void* neg_ptr = nullptr;
    void* dense_ptr = nullptr;
    if (dense) {
      dense_ptr = ws.ensure_buffer(3, secret.dense.size() * sizeof(std::uint16_t));
      upload(ws, dense_ptr, secret.dense.data(), secret.dense.size() * sizeof(std::uint16_t));
    } else {
      index_ptr = ws.ensure_buffer(1, secret.indices.size());
      neg_ptr = ws.ensure_buffer(2, secret.neg_start.size());
      upload(ws, index_ptr, secret.indices.data(), secret.indices.size());
      upload(ws, neg_ptr, secret.neg_start.data(), secret.neg_start.size());
    }
    void* output_ptr = ws.ensure_buffer(4, jobs * kDegree * sizeof(std::uint16_t));
    check_cuda(cudaEventRecord(event_of(ws, 0), stream_of(ws)), "cudaEventRecord");
    if (dense) {
      dense_inner_kernel<<<static_cast<unsigned>(jobs), 256, 0, stream_of(ws)>>>(
          static_cast<const std::uint16_t*>(poly_ptr), static_cast<const std::uint16_t*>(dense_ptr),
          static_cast<std::uint16_t*>(output_ptr), static_cast<int>(rank), kModulusQ, static_cast<int>(jobs));
    } else {
      sparse_inner_kernel<<<static_cast<unsigned>(jobs), 256, 0, stream_of(ws)>>>(
          static_cast<const std::uint16_t*>(poly_ptr), static_cast<const std::uint8_t*>(index_ptr),
          static_cast<const std::uint8_t*>(neg_ptr), static_cast<std::uint16_t*>(output_ptr), static_cast<int>(rank),
          secret.weight, kModulusQ, static_cast<int>(jobs));
    }
    finish_kernel(ws);
    std::vector<std::uint16_t> host(jobs * kDegree);
    download(ws, host.data(), output_ptr, host.size() * sizeof(std::uint16_t));
    store_polys(host, out);
    return Status::success();
  } catch (const CryptoFailure& failure) {
    return Status::failure(Errc::CryptoFailure, failure.what());
  }
}

Status inner_q_cuda(Backend backend, const std::vector<PolyQ>& vector, const std::vector<SparsePoly>& sparse,
                    PolyQ& out) {
  std::vector<PolyQ> batch;
  const Status status = inner_q_batch_cuda(backend, vector, sparse, 1, vector.size(), batch);
  if (!status.ok()) {
    return status;
  }
  out = batch.front();
  return Status::success();
}

Status inner_p_batch_cuda(Backend backend, const std::vector<PolyP>& polys, const std::vector<SparsePoly>& sparse,
                          std::size_t jobs, std::size_t rank, std::vector<PolyP>& out) {
  try {
    const bool dense = backend == Backend::CudaDense;
    const PackedSecret secret = pack_secrets(sparse, kModulusP, dense);
    if (!secret.same_weight) {
      return Status::failure(Errc::InvalidArgument, "sparse batch entries have different weights");
    }
    const auto flat = flatten_p(polys);
    ActiveDevice device;
    ComputeWorkspace& ws = device.ws;
    void* poly_ptr = ws.ensure_buffer(0, flat.size() * sizeof(std::uint16_t));
    upload(ws, poly_ptr, flat.data(), flat.size() * sizeof(std::uint16_t));
    void* index_ptr = nullptr;
    void* neg_ptr = nullptr;
    void* dense_ptr = nullptr;
    if (dense) {
      dense_ptr = ws.ensure_buffer(3, secret.dense.size() * sizeof(std::uint16_t));
      upload(ws, dense_ptr, secret.dense.data(), secret.dense.size() * sizeof(std::uint16_t));
    } else {
      index_ptr = ws.ensure_buffer(1, secret.indices.size());
      neg_ptr = ws.ensure_buffer(2, secret.neg_start.size());
      upload(ws, index_ptr, secret.indices.data(), secret.indices.size());
      upload(ws, neg_ptr, secret.neg_start.data(), secret.neg_start.size());
    }
    void* output_ptr = ws.ensure_buffer(4, jobs * kDegree * sizeof(std::uint16_t));
    check_cuda(cudaEventRecord(event_of(ws, 0), stream_of(ws)), "cudaEventRecord");
    if (dense) {
      dense_inner_kernel<<<static_cast<unsigned>(jobs), 256, 0, stream_of(ws)>>>(
          static_cast<const std::uint16_t*>(poly_ptr), static_cast<const std::uint16_t*>(dense_ptr),
          static_cast<std::uint16_t*>(output_ptr), static_cast<int>(rank), kModulusP, static_cast<int>(jobs));
    } else {
      sparse_inner_kernel<<<static_cast<unsigned>(jobs), 256, 0, stream_of(ws)>>>(
          static_cast<const std::uint16_t*>(poly_ptr), static_cast<const std::uint8_t*>(index_ptr),
          static_cast<const std::uint8_t*>(neg_ptr), static_cast<std::uint16_t*>(output_ptr), static_cast<int>(rank),
          secret.weight, kModulusP, static_cast<int>(jobs));
    }
    finish_kernel(ws);
    std::vector<std::uint16_t> host(jobs * kDegree);
    download(ws, host.data(), output_ptr, host.size() * sizeof(std::uint16_t));
    out.resize(jobs);
    for (std::size_t job = 0; job < jobs; ++job) {
      for (std::size_t coef = 0; coef < kDegree; ++coef) {
        out[job].coeffs[coef] = host[job * kDegree + coef];
      }
    }
    return Status::success();
  } catch (const CryptoFailure& failure) {
    return Status::failure(Errc::CryptoFailure, failure.what());
  }
}

Status inner_p_cuda(Backend backend, const std::vector<PolyP>& vector, const std::vector<SparsePoly>& sparse,
                    PolyP& out) {
  std::vector<PolyP> batch;
  const Status status = inner_p_batch_cuda(backend, vector, sparse, 1, vector.size(), batch);
  if (!status.ok()) {
    return status;
  }
  out = batch.front();
  return Status::success();
}

Status round_polynomials_q_cuda(const std::vector<PolyQ>& input, std::vector<PolyP>& output) {
  try {
    if (input.empty()) {
      output.clear();
      return Status::success();
    }
    const auto flat = flatten(input);
    ActiveDevice device;
    ComputeWorkspace& ws = device.ws;
    void* in_ptr = ws.ensure_buffer(0, flat.size() * sizeof(std::uint16_t));
    void* out_ptr = ws.ensure_buffer(5, flat.size() * sizeof(std::uint16_t));
    upload(ws, in_ptr, flat.data(), flat.size() * sizeof(std::uint16_t));
    launch_round(ws, static_cast<const std::uint16_t*>(in_ptr), static_cast<std::uint16_t*>(out_ptr),
                 static_cast<int>(flat.size()), false);
    std::vector<std::uint16_t> host(flat.size());
    download(ws, host.data(), out_ptr, host.size() * sizeof(std::uint16_t));
    output.resize(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
      for (std::size_t coef = 0; coef < kDegree; ++coef) {
        output[i].coeffs[coef] = host[i * kDegree + coef];
      }
    }
    return Status::success();
  } catch (const CryptoFailure& failure) {
    return Status::failure(Errc::CryptoFailure, failure.what());
  }
}

Status round_polynomials_p_cuda(const std::vector<PolyP>& input, std::vector<PolyT>& output) {
  try {
    if (input.empty()) {
      output.clear();
      return Status::success();
    }
    const auto flat = flatten_p(input);
    ActiveDevice device;
    ComputeWorkspace& ws = device.ws;
    void* in_ptr = ws.ensure_buffer(0, flat.size() * sizeof(std::uint16_t));
    void* out_ptr = ws.ensure_buffer(5, flat.size() * sizeof(std::uint16_t));
    upload(ws, in_ptr, flat.data(), flat.size() * sizeof(std::uint16_t));
    launch_round(ws, static_cast<const std::uint16_t*>(in_ptr), static_cast<std::uint16_t*>(out_ptr),
                 static_cast<int>(flat.size()), true);
    std::vector<std::uint16_t> host(flat.size());
    download(ws, host.data(), out_ptr, host.size() * sizeof(std::uint16_t));
    output.resize(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
      for (std::size_t coef = 0; coef < kDegree; ++coef) {
        output[i].coeffs[coef] = host[i * kDegree + coef];
      }
    }
    return Status::success();
  } catch (const CryptoFailure& failure) {
    return Status::failure(Errc::CryptoFailure, failure.what());
  }
}

Status dense_poly_product_cuda(const PolyQ& left, const PolyQ& right, PolyQ& out) {
  try {
    std::vector<std::uint16_t> lhs(left.coeffs.begin(), left.coeffs.end());
    std::vector<std::uint16_t> rhs(right.coeffs.begin(), right.coeffs.end());
    ActiveDevice device;
    ComputeWorkspace& ws = device.ws;
    void* left_ptr = ws.ensure_buffer(0, lhs.size() * sizeof(std::uint16_t));
    void* right_ptr = ws.ensure_buffer(3, rhs.size() * sizeof(std::uint16_t));
    void* output_ptr = ws.ensure_buffer(4, kDegree * sizeof(std::uint16_t));
    upload(ws, left_ptr, lhs.data(), lhs.size() * sizeof(std::uint16_t));
    upload(ws, right_ptr, rhs.data(), rhs.size() * sizeof(std::uint16_t));
    check_cuda(cudaEventRecord(event_of(ws, 0), stream_of(ws)), "cudaEventRecord");
    dense_matvec_kernel<<<dim3(1, 1), 256, 0, stream_of(ws)>>>(
        static_cast<const std::uint16_t*>(left_ptr), static_cast<const std::uint16_t*>(right_ptr),
        static_cast<std::uint16_t*>(output_ptr), 1, 0, kModulusQ, 1);
    finish_kernel(ws);
    std::vector<std::uint16_t> host(kDegree);
    download(ws, host.data(), output_ptr, host.size() * sizeof(std::uint16_t));
    for (std::size_t i = 0; i < kDegree; ++i) {
      out.coeffs[i] = host[i];
    }
    return Status::success();
  } catch (const CryptoFailure& failure) {
    return Status::failure(Errc::CryptoFailure, failure.what());
  }
}

}  // namespace smaug
