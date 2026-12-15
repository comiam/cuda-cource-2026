cmake_minimum_required(VERSION 3.18)
project(lab5 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
find_package(CUDAToolkit REQUIRED)
find_path(
  CUDNN_INCLUDE_DIR cudnn.h
  HINTS ENV CUDNN_ROOT ENV CONDA_PREFIX ${CUDAToolkit_INCLUDE_DIRS}
  PATH_SUFFIXES include)
find_library(
  CUDNN_LIBRARY cudnn
  HINTS ENV CUDNN_ROOT ENV CONDA_PREFIX ${CUDAToolkit_LIBRARY_DIR}
  PATH_SUFFIXES lib lib64)
if(NOT CUDNN_INCLUDE_DIR OR NOT CUDNN_LIBRARY)
  message(FATAL_ERROR "cuDNN not found; set CUDNN_ROOT")
endif()
add_library(lab5_core STATIC src/model.cu src/ops.cu)
target_include_directories(lab5_core PUBLIC include ${CUDNN_INCLUDE_DIR})
target_link_libraries(lab5_core PUBLIC CUDA::cudart CUDA::cublas ${CUDNN_LIBRARY})
add_executable(submission src/main.cu)
target_link_libraries(submission PRIVATE lab5_core)
add_executable(ops_check tests/ops_check.cu)
target_link_libraries(ops_check PRIVATE lab5_core)
add_executable(model_check tests/model_check.cu)
target_link_libraries(model_check PRIVATE lab5_core)
