cmake_minimum_required(VERSION 3.22)
project(pipeline LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

# CUDA (cudart + cublas)
find_package(CUDAToolkit REQUIRED)

# NCCL (set NCCL_ROOT if not bundled)
find_path(NCCL_INCLUDE_DIR nccl.h HINTS $ENV{NCCL_ROOT}/include)
find_library(NCCL_LIBRARY nccl HINTS $ENV{NCCL_ROOT}/lib $ENV{NCCL_ROOT}/lib64)
find_package(MPI REQUIRED)
if(NOT NCCL_INCLUDE_DIR OR NOT NCCL_LIBRARY)
  message(FATAL_ERROR "NCCL not found. Set NCCL_ROOT or ensure CUDA ships NCCL.")
endif()

# Library
add_library(pipeline STATIC
  src/scheduler.cpp
  src/comm_nccl.cpp
  src/ops_linear.cpp
)

target_include_directories(pipeline PUBLIC include ${NCCL_INCLUDE_DIR})
target_link_libraries(pipeline PUBLIC CUDA::cudart CUDA::cublas ${NCCL_LIBRARY} MPI::MPI_CXX)

# Enable CUDA separable compilation if/when you add .cu files
set_target_properties(pipeline PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

# Example
add_executable(hello examples/hello_pipeline.cu)
target_link_libraries(hello PRIVATE pipeline CUDA::cudart ${NCCL_LIBRARY})



# add_executable(hello_pipeline hello_pipeline.cu)
# target_link_libraries(hello_pipeline PRIVATE cudart)