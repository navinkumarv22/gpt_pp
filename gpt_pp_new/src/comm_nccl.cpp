#include "pipeline/comm.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace pipe {

// Helpers
static inline int env_int(const char* k, int def=-1) {
  const char* v = std::getenv(k); return v ? std::atoi(v) : def;
}
static inline void decode_cuda_ver(int v, int& major, int& minor) {
  // CUDA encodes as e.g. 12040 -> 12.4
  major = v / 1000;
  minor = (v % 1000) / 10;
}

void Communicator::check_cuda(cudaError_t e, const char* file, int line) {
  if (e == cudaSuccess) return;
  std::fprintf(stderr, "[rank%d] CUDA error: %s at %s:%d\n", rank_, cudaGetErrorString(e), file, line);
  std::fflush(stderr);
  MPI_Abort(mpi_comm_, 1);
}

void Communicator::check_nccl(ncclResult_t e, const char* file, int line) {
  if (e == ncclSuccess) return;
  std::fprintf(stderr, "[rank%d] NCCL error: %s at %s:%d\n", rank_, ncclGetErrorString(e), file, line);
  std::fflush(stderr);
  MPI_Abort(mpi_comm_, 1);
}

void Communicator::init_mpi(int device_id) {
  // --- MPI discovery ---------------------------------------------------------
  if (MPI_Comm_size(mpi_comm_, &world_) != MPI_SUCCESS ||
      MPI_Comm_rank(mpi_comm_, &rank_)  != MPI_SUCCESS) {
    std::fprintf(stderr, "MPI size/rank failed.\n"); std::fflush(stderr);
    MPI_Abort(mpi_comm_, 1);
  }

  // --- Early CUDA driver/runtime sanity check --------------------------------
  int drv=0, rt=0;
  // These do not require cudaSetDevice
  cudaError_t e1 = cudaDriverGetVersion(&drv);
  cudaError_t e2 = cudaRuntimeGetVersion(&rt);
  if (e1 != cudaSuccess || e2 != cudaSuccess) {
    std::fprintf(stderr, "[rank%d] Failed to query CUDA versions (driver=%d runtime=%d). "
                         "Is the NVIDIA driver installed and loaded?\n", rank_, drv, rt);
    std::fflush(stderr);
    MPI_Abort(mpi_comm_, 1);
  }
  int drvM=0, drvm=0, rtM=0, rtm=0;
  decode_cuda_ver(drv, drvM, drvm);
  decode_cuda_ver(rt,  rtM,  rtm);

  // If driver < runtime, NCCL init will crash; fail fast with guidance.
  if (drv < rt) {
    std::fprintf(stderr,
      "[rank%d] CUDA driver (%d.%d) is LOWER than CUDA runtime (%d.%d) linked with this binary.\n"
      "         Upgrade the NVIDIA driver OR rebuild against an older CUDA toolkit.\n"
      "         Driver=%d Runtime=%d (raw encodings). Aborting before NCCL.\n",
      rank_, drvM, drvm, rtM, rtm, drv, rt);
    std::fflush(stderr);
    MPI_Abort(mpi_comm_, 1);
  }

  // --- Device selection (local-rank mapping) ---------------------------------
  int device_count = 0;
  check_cuda(cudaGetDeviceCount(&device_count), __FILE__, __LINE__);

  // Prefer local rank env from OpenMPI / PMI
  int local_rank = env_int("OMPI_COMM_WORLD_LOCAL_RANK", -1);
  if (local_rank < 0) local_rank = env_int("MV2_COMM_WORLD_LOCAL_RANK", -1);
  if (local_rank < 0) local_rank = env_int("SLURM_LOCALID", -1);

  if (device_id < 0) {
    if (local_rank >= 0 && device_count > 0)
      device_id = local_rank % device_count;
    else
      device_id = rank_ % (device_count > 0 ? device_count : 1);
  }

  if (device_count == 0) {
    std::fprintf(stderr, "[rank%d] No CUDA devices visible. Check CUDA_VISIBLE_DEVICES.\n", rank_);
    std::fflush(stderr);
    MPI_Abort(mpi_comm_, 1);
  }
  if (device_id < 0 || device_id >= device_count) {
    std::fprintf(stderr, "[rank%d] Requested device %d but only %d device(s) visible.\n",
                 rank_, device_id, device_count);
    std::fflush(stderr);
    MPI_Abort(mpi_comm_, 1);
  }
  device_ = device_id;

  // Bind and print GPU diagnostics
  check_cuda(cudaSetDevice(device_), __FILE__, __LINE__);
  cudaDeviceProp prop{};
  check_cuda(cudaGetDeviceProperties(&prop, device_), __FILE__, __LINE__);

  int ncclVer = 0;
  ncclGetVersion(&ncclVer);
  std::printf("[rank%d/%d] Using GPU %d: %s (cc %d.%d)\n"
              "[rank%d] CUDA Driver %d.%d, Runtime %d.%d, NCCL %d.%d.%d\n",
              rank_, world_, device_, prop.name, prop.major, prop.minor,
              rank_, drvM, drvm, rtM, rtm, ncclVer/1000, (ncclVer%1000)/100, ncclVer%100);
  std::fflush(stdout);

  // Ensure CUDA context exists before NCCL (avoids some init errors)
  check_cuda(cudaFree(0), __FILE__, __LINE__);

  // --- NCCL bootstrap via MPI ------------------------------------------------
  ncclUniqueId id{};
  if (rank_ == 0) check_nccl(ncclGetUniqueId(&id), __FILE__, __LINE__);
  MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, mpi_comm_);

  // Create NCCL communicator
  check_nccl(ncclCommInitRank(&nccl_comm_, world_, id, rank_), __FILE__, __LINE__);

  // Comm stream
  check_cuda(cudaStreamCreateWithFlags(&comm_stream_, cudaStreamNonBlocking), __FILE__, __LINE__);

  inited_ = true;
}

void Communicator::send(const void* ptr, size_t count, ncclDataType_t dt, int dst) {
  if (!inited_) { std::fprintf(stderr, "Communicator not initialized\n"); std::fflush(stderr); MPI_Abort(mpi_comm_, 1); }
  check_nccl(ncclSend(ptr, count, dt, dst, nccl_comm_, comm_stream_), __FILE__, __LINE__);
}

void Communicator::recv(void* ptr, size_t count, ncclDataType_t dt, int src) {
  if (!inited_) { std::fprintf(stderr, "Communicator not initialized\n"); std::fflush(stderr); MPI_Abort(mpi_comm_, 1); }
  check_nccl(ncclRecv(ptr, count, dt, src, nccl_comm_, comm_stream_), __FILE__, __LINE__);
}

void Communicator::barrier() {
  MPI_Barrier(mpi_comm_);
}

Communicator::~Communicator() {
  if (comm_stream_) cudaStreamDestroy(comm_stream_);
  if (nccl_comm_)   ncclCommDestroy(nccl_comm_);
}

} // namespace pipe
