#include "pipeline/ops_linear.hpp"
#include <cstdio>
#include <cstdlib>

#define CUBLAS_CHECK(x) do{ auto _st=(x); if(_st!=CUBLAS_STATUS_SUCCESS){ \
  std::fprintf(stderr,"CUBLAS error %d at %s:%d\n",(int)_st,__FILE__,__LINE__); \
  std::abort(); }}while(0)

namespace pipe {

// Row-major trick: treat row-major (M x N) as column-major (N x M) with ld = N.
void linear_forward_fp32(cublasHandle_t h,
                         const float* X, const float* W,
                         float* Y, const LinearDims& d) {
  const float alpha = 1.0f, beta = 0.0f;
  // Y^T = W * X^T → (N x M) = (N x K) * (K x M)
  CUBLAS_CHECK(cublasSgemm(
    h,
    CUBLAS_OP_N, CUBLAS_OP_N,
    /*m=*/d.N, /*n=*/d.M, /*k=*/d.K,
    &alpha,
    /*A=*/W, /*lda=*/d.N,
    /*B=*/X, /*ldb=*/d.K,
    &beta,
    /*C=*/Y, /*ldc=*/d.N
  ));
}

void linear_backward_fp32(cublasHandle_t h,
                          const float* dY,
                          const float* X, const float* W,
                          float* dX, float* dW,
                          const LinearDims& d) {
  const float alpha = 1.0f, beta0 = 0.0f;

  // dW[N x K] = dY^T [N x M] * X [M x K]
  CUBLAS_CHECK(cublasSgemm(
    h,
    CUBLAS_OP_N, CUBLAS_OP_T,
    /*m=*/d.N, /*n=*/d.K, /*k=*/d.M,
    &alpha,
    /*A=*/dY, /*lda=*/d.N,   // dY col-major (N x M)
    /*B=*/X,  /*ldb=*/d.K,   // X  col-major (K x M) -> opT -> (M x K)
    &beta0,
    /*C=*/dW, /*ldc=*/d.N
  ));

  // dX[M x K] = dY [M x N] * W [N x K]
  CUBLAS_CHECK(cublasSgemm(
    h,
    CUBLAS_OP_T, CUBLAS_OP_T,
    /*m=*/d.K, /*n=*/d.M, /*k=*/d.N,
    &alpha,
    /*A=*/W,  /*lda=*/d.K,   // W col-major (K x N) -> opT -> (N x K)
    /*B=*/dY, /*ldb=*/d.N,   // dY col-major (N x M) -> opT -> (M x N)
    &beta0,
    /*C=*/dX, /*ldc=*/d.K
  ));
}

} // namespace pipe
