#pragma once

#include "smaug/backend.hpp"
#include "smaug/error.hpp"
#include "smaug/math/poly.hpp"
#include "smaug/math/sparse.hpp"

#include <vector>

namespace smaug {

// One matrix-vector product. transpose selects A^T.
Status matvec_q(Backend backend, const std::vector<PolyQ>& matrix, const std::vector<SparsePoly>& vector,
                std::vector<PolyQ>& out, bool transpose);

Status inner_p(Backend backend, const std::vector<PolyP>& vector, const std::vector<SparsePoly>& sparse,
               PolyP& out);

Status inner_q(Backend backend, const std::vector<PolyQ>& vector, const std::vector<SparsePoly>& sparse,
               PolyQ& out);

// Batched matrix-vector products. `jobs` matrices are contiguous in `matrices`.
// Jobs that exceed device memory or the CUDA grid limit are split into chunks.
// A batch is one parameter set: every job has the same rank and polynomial weight.
Status matvec_q_batch(Backend backend, const std::vector<PolyQ>& matrices, const std::vector<SparsePoly>& vectors,
                      std::size_t jobs, std::size_t rank, std::vector<PolyQ>& out, bool transpose);

// One polynomial per job. `polys` and `sparse` contain `jobs * rank` entries.
Status inner_q_batch(Backend backend, const std::vector<PolyQ>& polys, const std::vector<SparsePoly>& sparse,
                     std::size_t jobs, std::size_t rank, std::vector<PolyQ>& out);
Status inner_p_batch(Backend backend, const std::vector<PolyP>& polys, const std::vector<SparsePoly>& sparse,
                     std::size_t jobs, std::size_t rank, std::vector<PolyP>& out);

// Exact q-to-p rounding. CUDA backends run the same integer map on the device.
Status round_polynomials_q(Backend backend, const std::vector<PolyQ>& input, std::vector<PolyP>& output);
Status round_polynomials_p(Backend backend, const std::vector<PolyP>& input, std::vector<PolyT>& output);

// One dense polynomial times one ternary polynomial. All backends use the same operand.
Status multiply_dense_by_ternary(Backend backend, const PolyQ& factor, const SparsePoly& ternary, PolyQ& out);

// Dense-by-dense schoolbook. Supported on cpu-dense and cuda-dense.
Status multiply_dense_by_dense(Backend backend, const PolyQ& left, const PolyQ& right, PolyQ& out);

// Test hook. Zero restores the memory-and-grid chunk limit.
void set_test_batch_chunk_jobs(std::size_t jobs);

}  // namespace smaug
