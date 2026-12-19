cmake_minimum_required(VERSION 3.20)
project(lab4 LANGUAGES CXX CUDA)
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

option(LAB4_RESIDENT "Upload a shuffled epoch at once" ON)
option(LAB4_GRAPHS "Replay each resident training epoch as a CUDA graph" OFF)
if(LAB4_GRAPHS AND NOT LAB4_RESIDENT)
  message(FATAL_ERROR "LAB4_GRAPHS requires LAB4_RESIDENT=ON to keep the epoch on the GPU")
endif()
add_library(network STATIC src/network.cu)
target_include_directories(
  network
  PUBLIC include
  PRIVATE ${CUDNN_INCLUDE_DIR})
target_link_libraries(network PUBLIC CUDA::cudart ${CUDNN_LIBRARY})
target_compile_features(network PRIVATE cuda_std_17)
target_compile_definitions(network PRIVATE LAB4_RESIDENT=$<BOOL:${LAB4_RESIDENT}>)
target_compile_options(network PRIVATE -lineinfo)
if(LAB4_GRAPHS)
  target_compile_definitions(network PRIVATE TRAINING_GRAPHS=1)
  target_compile_options(network PRIVATE --default-stream=per-thread)
endif()

add_executable(submission src/main.cpp)
target_compile_features(submission PRIVATE cxx_std_17)
target_link_libraries(submission PRIVATE network)
add_executable(probe EXCLUDE_FROM_ALL tests/probe.cpp)
target_compile_features(probe PRIVATE cxx_std_17)
target_link_libraries(probe PRIVATE network)
