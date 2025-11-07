#include "pipeline/ops.hpp"
#include <cassert>

namespace pipe {

// All matrices are row-major in user code.
// We call cuBLAS treating them as column-major with swapped dims.
// lda/ldb/ldc are the "rows" in the column-major view.

void linear_forward_fp32(cublasHandle_t h,
                         const float* X, const float* W,
                         float* Y, const LinearDims& d) {
  // Y[MxN] row-major  == col-major (N x M) with ldY = N
  // W[NxK] row-major  == col-major (K x N) with ldW = K
  // X[MxK] row-major  == col-major (K x M) with ldX = K
  const float alpha = 1.0f, beta = 0.0f;
  // Compute Y^T = W * X^T  → cublasSgemm(N, N, N, M, K)
  CUBLAS_CHECK( cublasSgemm(h,
    CUBLAS_OP_N, CUBLAS_OP_N,
    /*m=*/d.N, /*n=*/d.M, /*k=*/d.K,
    &alpha,
    /*A=*/W, /*lda=*/d.N,     // W: (N x K) row-major → col-major (K x N) but opN expects (N x K) in math; this trick works because of ld
    /*B=*/X, /*ldb=*/d.K,     // X: (M x K) row-major → col-major (K x M)
    &beta,
    /*C=*/Y, /*ldc=*/d.N      // Y: (M x N) row-major → col-major (N x M)
  ));
}

void linear_backward_fp32(cublasHandle_t h,
                          const float* dY,
                          const float* X, const float* W,
                          float* dX, float* dW,
                          const LinearDims& d) {
  const float alpha = 1.0f, beta0 = 0.0f;

  // dW[NxK] = dY^T[NxM] * X[MxK]
  // In col-major view:
  // dY: (M x N) row-major → col-major (N x M)
  // X : (M x K) row-major → col-major (K x M) → need (M x K) ⇒ opB = T
  CUBLAS_CHECK( cublasSgemm(h,
    CUBLAS_OP_N, CUBLAS_OP_T,
    /*m=*/d.N, /*n=*/d.K, /*k=*/d.M,
    &alpha,
    /*A=*/dY, /*lda=*/d.N,  // dY col-major (N x M)
    /*B=*/X,  /*ldb=*/d.K,  // X  col-major (K x M), opT → (M x K)
    &beta0,
    /*C=*/dW, /*ldc=*/d.N   // dW col-major (N x K) → row-major (N x K)
  ));

  // dX[MxK] = dY[MxN] * W[NxK]
  // In col-major view:
  // dY: (M x N) row-major → col-major (N x M) → need (M x N) ⇒ opA = T
  // W : (N x K) row-major → col-major (K x N) → need (N x K) ⇒ opB = T
  CUBLAS_CHECK( cublasSgemm(h,
    CUBLAS_OP_T, CUBLAS_OP_T,
    /*m=*/d.K, /*n=*/d.M, /*k=*/d.N,
    &alpha,
    /*A=*/W,  /*lda=*/d.K,  // W col-major (K x N), opT → (N x K)
    /*B=*/dY, /*ldb=*/d.N,  // dY col-major (N x M), opT → (M x N)
    &beta0,
    /*C=*/dX, /*ldc=*/d.K   // dX col-major (K x M) → row-major (M x K)
  ));
}

} // namespace pipe
