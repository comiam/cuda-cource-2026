cmake_minimum_required(VERSION 3.20)

project(lab4 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

set(CUDNN_ROOT
    ""
    CACHE PATH "cuDNN installation prefix")
find_path(
  CUDNN_INCLUDE_DIR
  NAMES cudnn.h
  HINTS ${CUDNN_ROOT} "$ENV{CUDNN_ROOT}" "$ENV{CONDA_PREFIX}"
  PATH_SUFFIXES include targets/x86_64-linux/include)
find_library(
  CUDNN_LIBRARY
  NAMES cudnn
  HINTS ${CUDNN_ROOT} "$ENV{CUDNN_ROOT}" "$ENV{CONDA_PREFIX}"
  PATH_SUFFIXES lib lib64 targets/x86_64-linux/lib)

if(NOT CUDNN_INCLUDE_DIR OR NOT CUDNN_LIBRARY)
  message(FATAL_ERROR "cuDNN not found. Set CUDNN_ROOT to its installation prefix.")
endif()

add_library(lab4_core STATIC src/network.cu src/reduce.cu src/data_io.cpp)

target_include_directories(lab4_core PUBLIC include ${CUDNN_INCLUDE_DIR})
target_link_libraries(lab4_core PUBLIC CUDA::cudart CUDA::cublas ${CUDNN_LIBRARY})
target_compile_options(lab4_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
set_target_properties(lab4_core PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17)

add_executable(submission src/main.cu)
target_link_libraries(submission PRIVATE lab4_core)
set_target_properties(submission PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17)

add_executable(gradcheck tests/gradcheck.cu)
target_link_libraries(gradcheck PRIVATE lab4_core)
set_target_properties(gradcheck PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17)

add_executable(reduce_check tests/reduce_check.cu)
target_link_libraries(reduce_check PRIVATE lab4_core)
set_target_properties(reduce_check PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17)

add_executable(bench src/bench.cu)
target_link_libraries(bench PRIVATE lab4_core)
set_target_properties(bench PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17)
