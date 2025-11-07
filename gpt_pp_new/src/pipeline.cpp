// #include <mpi.h>
// #if defined(__has_include)
//   #if __has_include(<cuda_runtime.h>)
//     #include <cuda_runtime.h>
//   #elif __has_include(<cuda_runtime_api.h>)
//     #include <cuda_runtime_api.h>
//   #else
//     #error "CUDA headers not found: install the CUDA toolkit or add its include path (e.g., -I/usr/local/cuda/include)"
//   #endif
// #else
//   /* Fallback: attempt the common header and let the compiler error give guidance if missing. */
//   #include <cuda_runtime.h>
// #endif
// #include <nccl.h>
// #include <cstdio>
// #include <vector>
// #include <numeric>
// #include <cassert>
// #include "pipeline/scheduler.hpp"

// #define CHECK_MPI(x) do{ int e=(x); if(e!=MPI_SUCCESS){fprintf(stderr,"MPI error %d at %s:%d\n",e,__FILE__,__LINE__); MPI_Abort(MPI_COMM_WORLD, e);} }while(0)
// #define CHECK_CUDA(x) do{ auto e=(x); if(e!=cudaSuccess){fprintf(stderr,"CUDA %s at %s:%d\n",cudaGetErrorString(e),__FILE__,__LINE__); MPI_Abort(MPI_COMM_WORLD, 1);} }while(0)
// #define CHECK_NCCL(x) do{ auto e=(x); if(e!=ncclSuccess){fprintf(stderr,"NCCL %s at %s:%d\n",ncclGetErrorString(e),__FILE__,__LINE__); MPI_Abort(MPI_COMM_WORLD, 1);} }while(0)

// __global__ void scale_kernel(float* x, float scale, size_t n){
//   size_t i = blockIdx.x * blockDim.x + threadIdx.x;
//   if (i < n) x[i] *= scale;
// }

// int main(int argc, char** argv) {
//   CHECK_MPI(MPI_Init(&argc, &argv));
//   int world=1, rank=0;
//   CHECK_MPI(MPI_Comm_size(MPI_COMM_WORLD, &world));
//   CHECK_MPI(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
//   if (world != 2) {
//     if (rank == 0) std::fprintf(stderr, "Run with -np 2 for this hello.\n");
//     MPI_Abort(MPI_COMM_WORLD, 1);
//   }

//   int device_count=0; CHECK_CUDA(cudaGetDeviceCount(&device_count));
//   CHECK_CUDA(cudaSetDevice(rank % device_count));

//   // Bootstrap NCCL
//   ncclUniqueId id;
//   if (rank == 0) CHECK_NCCL(ncclGetUniqueId(&id));
//   CHECK_MPI(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));
//   ncclComm_t comm; CHECK_NCCL(ncclCommInitRank(&comm, world, id, rank));

//   cudaStream_t compute, comms;
//   CHECK_CUDA(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
//   CHECK_CUDA(cudaStreamCreateWithFlags(&comms,  cudaStreamNonBlocking));

//   // Synthetic activation tensor [B, T, D]
//   const int B=4, T=8, D=16;
//   const int K=4; // microbatches
//   const size_t elems = size_t(B/K) * T * D; // per microbatch
//   const size_t bytes = elems * sizeof(float);

//   // Buffers per microbatch
//   std::vector<float*> act(K, nullptr);   // boundary activation (fwd)
//   std::vector<float*> grad(K, nullptr);  // boundary grad (bwd)
//   for (int m=0; m<K; ++m) {
//     CHECK_CUDA(cudaMalloc(&act[m],  bytes));
//     CHECK_CUDA(cudaMalloc(&grad[m], bytes));
//   }


//   const int S = world;


//   auto plan = pipe::make_1f1b_plan(/*num_stages=*/S, /*chunks=*/K, /*stage_idx=*/rank);

//   // Host scratch for checksums
//   std::vector<float> hbuf(elems);

//   if (rank == 0) std::puts("hello_pipeline: rank 0 sends →, receives ←");
//   if (rank == 1) std::puts("hello_pipeline: rank 1 receives →, sends ←");

//   // Drive the schedule
// for (const auto& step : plan) {
//   if (step.type == pipe::StepType::Forward) {
//     if (rank == 0) {
//       // produce activation (as before) and SEND → rank 1
//       // ... (unchanged) ...
//       CHECK_NCCL(ncclGroupStart());
//       CHECK_NCCL(ncclSend((const void*)act[step.microbatch], elems, ncclFloat, 1, comm, comms));
//       CHECK_NCCL(ncclGroupEnd());
//     } else {
//       // RECV ← rank 0 and do compute (scale *2)
//       CHECK_NCCL(ncclGroupStart());
//       CHECK_NCCL(ncclRecv((void*)act[step.microbatch], elems, ncclFloat, 0, comm, comms));
//       CHECK_NCCL(ncclGroupEnd());
//       int block=256, grid=(int)((elems + block - 1)/block);
//       scale_kernel<<<grid, block, 0, compute>>>(act[step.microbatch], 2.0f, elems);
//       CHECK_CUDA(cudaGetLastError());
//     }
//   } else if (step.type == pipe::StepType::Backward) {
//     if (rank == 1) {
//       // seed grad, apply dX = 2*dY, SEND ← to rank 0
//       static __global__ void kfill(float* p, float v, size_t n){
//         size_t i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) p[i]=v;
//       }
//       int block=256, grid=(int)((elems + block - 1)/block);
//       kfill<<<grid, block, 0, compute>>>(grad[step.microbatch], 1.0f, elems);
//       scale_kernel<<<grid, block, 0, compute>>>(grad[step.microbatch], 2.0f, elems);
//       CHECK_NCCL(ncclGroupStart());
//       CHECK_NCCL(ncclSend((const void*)grad[step.microbatch], elems, ncclFloat, 0, comm, comms));
//       CHECK_NCCL(ncclGroupEnd());
//     } else {
//       // RECV → from rank 1
//       CHECK_NCCL(ncclGroupStart());
//       CHECK_NCCL(ncclRecv((void*)grad[step.microbatch], elems, ncclFloat, 1, comm, comms));
//       CHECK_NCCL(ncclGroupEnd());
//     }
//   } else {
//     // NOOP: do nothing on this clock (only appears when S>2)
//   }

//   CHECK_CUDA(cudaStreamSynchronize(compute));
//   CHECK_CUDA(cudaStreamSynchronize(comms));
// }

//   // Quick correctness signal:
//   // Rank1: sum of forward outputs should be 2 * sum(inputs).
//   // Rank0: sum of received grads should be 2 * elems * K (since each dY was ones).
//   if (rank == 1) {
//     double total=0.0;
//     for (int m=0; m<K; ++m) {
//       CHECK_CUDA(cudaMemcpy(hbuf.data(), act[m], bytes, cudaMemcpyDeviceToHost));
//       total += std::accumulate(hbuf.begin(), hbuf.end(), 0.0);
//     }
//     std::printf("[rank1] sum(y over all microbatches) = %.1f (expected ~ %.1f)\n",
//                 total, 2.0 * double(K) * double(elems) * (10.0 + (K-1)/2.0));
//   } else {
//     double gsum=0.0;
//     for (int m=0; m<K; ++m) {
//       CHECK_CUDA(cudaMemcpy(hbuf.data(), grad[m], bytes, cudaMemcpyDeviceToHost));
//       gsum += std::accumulate(hbuf.begin(), hbuf.end(), 0.0);
//     }
//     std::printf("[rank0] sum(grad at boundary) = %.1f (expected %.1f)\n",
//                 gsum, 2.0 * double(K) * double(elems));
//   }

//   for (int m=0; m<K; ++m) { cudaFree(act[m]); cudaFree(grad[m]); }
//   ncclCommDestroy(comm);
//   cudaStreamDestroy(compute);
//   cudaStreamDestroy(comms);
//   MPI_Finalize();
//   return 0;
// }
