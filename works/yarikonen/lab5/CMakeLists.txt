cmake_minimum_required(VERSION 3.18)
project(lab5 LANGUAGES CXX CUDA)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/$<0:>")
find_package(CUDAToolkit REQUIRED)
find_path(
  CUDNN_INCLUDE_DIR cudnn.h
  HINTS ${CUDNN_ROOT} ENV CUDNN_ROOT ${CUDAToolkit_INCLUDE_DIRS}
  PATH_SUFFIXES include REQUIRED)
find_library(
  CUDNN_LIBRARY cudnn
  HINTS ${CUDNN_ROOT} ENV CUDNN_ROOT ${CUDAToolkit_LIBRARY_DIR}
  PATH_SUFFIXES lib lib64 lib/x64 REQUIRED)
add_library(network STATIC src/network.cu src/ops.cu src/scan.cu)
target_include_directories(network PUBLIC include ${CUDNN_INCLUDE_DIR})
target_link_libraries(network PUBLIC CUDA::cudart CUDA::cublas ${CUDNN_LIBRARY})
add_executable(submission src/main.cpp src/data.cpp)
target_link_libraries(submission PRIVATE network)
add_executable(check_gpu EXCLUDE_FROM_ALL tests/check_gpu.cu)
target_link_libraries(check_gpu PRIVATE network)
