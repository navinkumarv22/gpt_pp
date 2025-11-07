#include <mpi.h>
#include <cuda_runtime.h>
#include <nccl.h>
#include <cstdio>
#include <vector>
#include <numeric>
#include <cassert>

#include "pipeline/scheduler.hpp"
#include "pipeline/comm.hpp"
#include <device_launch_parameters.h>

#define CHECK_CUDA(x) do{ auto e=(x); if(e!=cudaSuccess){ \
  fprintf(stderr,"CUDA %s at %s:%d\n",cudaGetErrorString(e),__FILE__,__LINE__); \
  MPI_Abort(MPI_COMM_WORLD,1);} }while(0)

__global__ void scale_kernel(float* x, float scale, size_t n){
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] *= scale;
}
__global__ void kfill(float* p, float v, size_t n){
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = v;
}

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);

  // Build communicator (sets device = rank % ndev, bootstraps NCCL, creates stream)
  pipe::Communicator comm;
  comm.init_mpi();

  const int world = comm.world_size();
  const int rank  = comm.rank();
  if (world != 2) {
    if (rank == 0) std::fprintf(stderr, "Run with: mpirun -np 2 ./hello\n");
    MPI_Abort(MPI_COMM_WORLD, 1);
  }

  cudaStream_t compute;
  CHECK_CUDA(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));

  // Activation tensor per microbatch [B/K, T, D]
  const int B=4, T=8, D=16, K=4;
  const size_t elems = size_t(B/K) * T * D;
  const size_t bytes = elems * sizeof(float);

  std::vector<float*> act(K, nullptr);   // boundary activations
  std::vector<float*> grad(K, nullptr);  // boundary grads
  for (int m=0; m<K; ++m) {
    CHECK_CUDA(cudaMalloc(&act[m],  bytes));
    CHECK_CUDA(cudaMalloc(&grad[m], bytes));
  }

  // 1F1B plan
  auto plan = pipe::make_1f1b_plan(/*S=*/world, /*K=*/K, /*stage=*/rank);

  if (rank == 0) std::puts("hello_pipeline (1F1B): rank0 sends →, receives ←");
  if (rank == 1) std::puts("hello_pipeline (1F1B): rank1 receives →, sends ←");

  // Work buffers for host-side checks
  std::vector<float> hbuf(elems);

  for (const auto& step : plan) {
    if (step.type == pipe::StepType::Forward) {
      if (rank == 0) {
        // Fill a recognizable pattern per microbatch and send →
        std::vector<float> h(elems, float(10 + step.microbatch));
        CHECK_CUDA(cudaMemcpyAsync(act[step.microbatch], h.data(), bytes, cudaMemcpyHostToDevice, compute));
        CHECK_CUDA(cudaStreamSynchronize(compute));
        comm.send((const void*)act[step.microbatch], elems, ncclFloat, /*dst*/1);
      } else { // rank 1
        comm.recv((void*)act[step.microbatch], elems, ncclFloat, /*src*/0);
        int block=256, grid=(int)((elems + block - 1)/block);
        scale_kernel<<<grid, block, 0, compute>>>(act[step.microbatch], 2.0f, elems);
        CHECK_CUDA(cudaGetLastError());
      }
    } else if (step.type == pipe::StepType::Backward) {
      if (rank == 1) {
        int block=256, grid=(int)((elems + block - 1)/block);
        kfill<<<grid, block, 0, compute>>>(grad[step.microbatch], 1.0f, elems); // dY=1
        CHECK_CUDA(cudaGetLastError());
        scale_kernel<<<grid, block, 0, compute>>>(grad[step.microbatch], 2.0f, elems); // dX = 2*dY
        CHECK_CUDA(cudaGetLastError());
        comm.send((const void*)grad[step.microbatch], elems, ncclFloat, /*dst*/0);
      } else { // rank 0
        comm.recv((void*)grad[step.microbatch], elems, ncclFloat, /*src*/1);
      }
    } else {
      // NOOP (for S>2). Not used for S=2.
    }

    // Sync streams
    CHECK_CUDA(cudaStreamSynchronize(compute));
    CHECK_CUDA(cudaStreamSynchronize(comm.comm_stream()));
    comm.barrier(); // keep clocks aligned for clarity in this example
  }

  // Quick correctness cue
  if (rank == 1) {
    double total=0.0;
    for (int m=0; m<K; ++m) {
      CHECK_CUDA(cudaMemcpy(hbuf.data(), act[m], bytes, cudaMemcpyDeviceToHost));
      total += std::accumulate(hbuf.begin(), hbuf.end(), 0.0);
    }
    std::printf("[rank1] sum(y) over all microbatches = %.1f\n", total);
  } else {
    double gsum=0.0;
    for (int m=0; m<K; ++m) {
      CHECK_CUDA(cudaMemcpy(hbuf.data(), grad[m], bytes, cudaMemcpyDeviceToHost));
      gsum += std::accumulate(hbuf.begin(), hbuf.end(), 0.0);
    }
    std::printf("[rank0] sum(boundary grads) = %.1f (expect ~ %g)\n",
                gsum, 2.0 * double(K) * double(elems));
  }

  for (int m=0; m<K; ++m) { cudaFree(act[m]); cudaFree(grad[m]); }
  cudaStreamDestroy(compute);
  MPI_Finalize();
  return 0;
}
