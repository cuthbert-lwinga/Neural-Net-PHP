#include "neuralnet/ops.h"

#include "neuralnet/thread_pool.h"

#include <algorithm>
#include <stdexcept>

namespace nn::ops {

namespace {

// Below this many multiply-adds, threads cost more than they save.
constexpr int64_t kParallelFlops = 1 << 18;
// Elementwise loops: minimum items per thread.
constexpr int64_t kElementChunk = 1 << 15;

using Stride = Eigen::OuterStride<>;
using StridedMap = Eigen::Map<MatRM, Eigen::Unaligned, Stride>;
using ConstStridedMap = Eigen::Map<const MatRM, Eigen::Unaligned, Stride>;

// Multiply rows [r0, r1) and columns [c0, c1) of C.
void gemm_block(const float* A, const float* B, float* C, int64_t M, int64_t N, int64_t K, bool ta, bool tb,
                bool acc, int64_t r0, int64_t r1, int64_t c0, int64_t c1) {
    const int64_t rows = r1 - r0, cols = c1 - c0;
    if (rows <= 0 || cols <= 0) return;
    StridedMap Cb(C + r0 * N + c0, rows, cols, Stride(N));

    // op(A) rows r0..r1: if A is stored [M x K] these are contiguous rows; if stored [K x M]
    // (trans_a) they are columns of the stored matrix, i.e. a strided block transposed.
    auto run = [&](const auto& Ablk) {
        if (!tb) {
            ConstStridedMap Bb(B + c0, K, cols, Stride(N));  // columns c0..c1 of B [K x N]
            if (acc) Cb.noalias() += Ablk * Bb;
            else Cb.noalias() = Ablk * Bb;
        } else {
            ConstStridedMap Bb(B + c0 * K, cols, K, Stride(K));  // rows c0..c1 of B stored [N x K]
            if (acc) Cb.noalias() += Ablk * Bb.transpose();
            else Cb.noalias() = Ablk * Bb.transpose();
        }
    };
    if (!ta) {
        ConstStridedMap Ab(A + r0 * K, rows, K, Stride(K));
        run(Ab);
    } else {
        ConstStridedMap Ab(A + r0, K, rows, Stride(M));  // columns r0..r1 of stored [K x M]
        run(Ab.transpose());
    }
}

}  // namespace

void gemm(const float* A, const float* B, float* C, int64_t M, int64_t N, int64_t K, bool trans_a, bool trans_b,
          bool accumulate) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0) {
        if (!accumulate) MatMap(C, M, N).setZero();
        return;
    }
    ThreadPool& pool = ThreadPool::global();
    const int64_t threads = static_cast<int64_t>(pool.concurrency());
    const int64_t flops = M * N * K;

    if (threads <= 1 || flops < kParallelFlops) {
        gemm_block(A, B, C, M, N, K, trans_a, trans_b, accumulate, 0, M, 0, N);
        return;
    }
    // Enough work per thread for each chunk to stay above the threshold.
    const int64_t max_chunks = std::max<int64_t>(1, flops / kParallelFlops);
    if (M >= 2 * threads || M >= N) {
        int64_t min_rows = std::max<int64_t>(1, M / max_chunks);
        pool.parallel_for(M, min_rows, [&](int64_t r0, int64_t r1) {
            gemm_block(A, B, C, M, N, K, trans_a, trans_b, accumulate, r0, r1, 0, N);
        });
    } else {
        int64_t min_cols = std::max<int64_t>(16, N / max_chunks);
        pool.parallel_for(N, min_cols, [&](int64_t c0, int64_t c1) {
            gemm_block(A, B, C, M, N, K, trans_a, trans_b, accumulate, 0, M, c0, c1);
        });
    }
}

void matmul(const Tensor& A, const Tensor& B, Tensor& out, bool trans_a, bool trans_b, bool accumulate) {
    const int64_t a_rows = A.rows(), a_cols = A.cols();
    const int64_t b_rows = B.rows(), b_cols = B.cols();
    const int64_t M = trans_a ? a_cols : a_rows;
    const int64_t K = trans_a ? a_rows : a_cols;
    const int64_t Kb = trans_b ? b_cols : b_rows;
    const int64_t N = trans_b ? b_rows : b_cols;
    if (K != Kb)
        throw std::invalid_argument("matmul: inner sizes differ (" + shape_str(A.shape()) + " x " + shape_str(B.shape()) + ")");
    if (accumulate) {
        if (out.rows() != M || out.cols() != N) throw std::invalid_argument("matmul: accumulate target has wrong shape");
    } else {
        out.resize({M, N});
    }
    gemm(A.data(), B.data(), out.data(), M, N, K, trans_a, trans_b, accumulate);
}

void parallel_elements(int64_t n, const std::function<void(int64_t, int64_t)>& fn) {
    if (n < 2 * kElementChunk) {
        fn(0, n);
        return;
    }
    ThreadPool::global().parallel_for(n, kElementChunk, fn);
}

}  // namespace nn::ops
