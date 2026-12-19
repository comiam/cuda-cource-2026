cmake_minimum_required(VERSION 3.20)
project(lab5 LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)
find_path(
  CUDNN_INCLUDE_DIR cudnn.h
  HINTS ${CUDAToolkit_INCLUDE_DIRS} ENV CUDNN_ROOT
  PATH_SUFFIXES include)
find_library(
  CUDNN_LIBRARY cudnn
  HINTS ${CUDAToolkit_LIBRARY_DIR} ENV CUDNN_ROOT
  PATH_SUFFIXES lib lib64)
if(NOT CUDNN_INCLUDE_DIR OR NOT CUDNN_LIBRARY)
  message(FATAL_ERROR "Set CUDNN_ROOT to the cuDNN installation prefix")
endif()

option(LAB5_VECTOR_INPUT "Normalize four pixels per memory instruction" ON)
option(LAB5_GRAPHS "Replay forward and backward as CUDA graphs" OFF)
add_library(network STATIC src/network.cpp src/layer.cpp src/ops.cu)
target_include_directories(network PUBLIC include ${CUDNN_INCLUDE_DIR})
target_link_libraries(network PUBLIC CUDA::cudart ${CUDNN_LIBRARY})
target_compile_features(network PUBLIC cxx_std_17 cuda_std_17)
target_compile_definitions(network PRIVATE LAB5_VECTOR_INPUT=$<BOOL:${LAB5_VECTOR_INPUT}>)
target_compile_options(network PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
if(LAB5_GRAPHS)
  target_compile_definitions(network PRIVATE TRAINING_GRAPHS=1)
  target_compile_definitions(network
                             PUBLIC $<$<COMPILE_LANGUAGE:CXX>:CUDA_API_PER_THREAD_DEFAULT_STREAM=1>)
  target_compile_options(network PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--default-stream=per-thread>)
endif()

add_executable(submission src/main.cpp)
target_link_libraries(submission PRIVATE network)
add_executable(probe EXCLUDE_FROM_ALL tests/probe.cpp)
target_link_libraries(probe PRIVATE network)
