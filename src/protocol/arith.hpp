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
Status matvec_q_batch(Backend backend, const std::vector<PolyQ>& matrices, const std::vector<SparsePoly>& vectors,
                      std::size_t jobs, std::size_t rank, std::vector<PolyQ>& out, bool transpose);

// Exact q-to-p rounding. CUDA backends run the same integer map on the device.
Status round_polynomials_q(Backend backend, const std::vector<PolyQ>& input, std::vector<PolyP>& output);

}  // namespace smaug
