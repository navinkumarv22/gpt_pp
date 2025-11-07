#pragma once
#include <nccl.h>
#include <mpi.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <string>

namespace pipe {

struct Communicator {
  // Construct with existing MPI communicator (defaults to MPI_COMM_WORLD)
  explicit Communicator(MPI_Comm mpi_comm = MPI_COMM_WORLD)
  : mpi_comm_(mpi_comm) {}

  // Initialize: set device, bootstrap NCCL via MPI, create streams.
  // device_id = -1 → use (rank % device_count)
  void init_mpi(int device_id = -1);

  // Basic P2P
  void send(const void* ptr, size_t count, ncclDataType_t dt, int dst);
  void recv(void* ptr, size_t count, ncclDataType_t dt, int src);

  // Sync all ranks (MPI barrier)
  void barrier();

  // Accessors
  int world_size() const { return world_; }
  int rank() const { return rank_; }
  int device() const { return device_; }
  cudaStream_t comm_stream() const { return comm_stream_; }

  // Cleanup
  ~Communicator();

private:
  // Non-copy
  Communicator(const Communicator&) = delete;
  Communicator& operator=(const Communicator&) = delete;

  void check_cuda(cudaError_t e, const char* file, int line);
  void check_nccl(ncclResult_t e, const char* file, int line);

private:
  MPI_Comm mpi_comm_{MPI_COMM_WORLD};
  int world_{1};
  int rank_{0};
  int device_{-1};

  ncclComm_t nccl_comm_{};
  cudaStream_t comm_stream_{};
  bool inited_{false};
};

} // namespace pipe
