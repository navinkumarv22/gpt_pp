#pragma once
#include <cublas_v2.h>
#include <cuda_runtime.h>

namespace pipe {

struct LinearDims {
  // Y[M x N] = X[M x K] * W^T[N x K], row-major
  int M, K, N;
};

// Forward: Y = X * W^T (no bias for v1)
void linear_forward_fp32(cublasHandle_t h,
                         const float* X, const float* W,
                         float* Y, const LinearDims& d);

// Backward: given dY, compute dX and dW (accumulation friendly; db omitted)
void linear_backward_fp32(cublasHandle_t h,
                          const float* dY,
                          const float* X, const float* W,
                          float* dX, float* dW,
                          const LinearDims& d);

} // namespace pipe
