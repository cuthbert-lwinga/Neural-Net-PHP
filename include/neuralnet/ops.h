// Core maths used by the layers.
#pragma once

#include "neuralnet/tensor.h"

#include <functional>

namespace nn::ops {

// C = op(A) * op(B), or C += op(A) * op(B) when accumulate is true.
// A is stored [M x K] (or [K x M] if trans_a), B is [K x N] (or [N x K] if trans_b),
// C is [M x N]; all row-major. Eigen does the multiply; large products are split
// across the thread pool by rows of C, or by columns when there are few rows
// (batch-1 inference).
void gemm(const float* A, const float* B, float* C, int64_t M, int64_t N, int64_t K,
          bool trans_a, bool trans_b, bool accumulate);

// Tensor helper: returns op(A) * op(B) into out (resized), using the 2-D views.
void matmul(const Tensor& A, const Tensor& B, Tensor& out, bool trans_a = false, bool trans_b = false,
            bool accumulate = false);

// Runs fn(begin, end) over n elements on the global pool, splitting only when n is big
// enough for threads to pay off.
void parallel_elements(int64_t n, const std::function<void(int64_t, int64_t)>& fn);

}  // namespace nn::ops
