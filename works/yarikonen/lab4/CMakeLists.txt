cmake_minimum_required(VERSION 3.18)
project(lab4 LANGUAGES CXX CUDA)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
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
add_library(network STATIC src/model.cu src/loss.cu src/backward.cu)
target_include_directories(network PUBLIC include ${CUDNN_INCLUDE_DIR})
target_link_libraries(network PUBLIC CUDA::cudart ${CUDNN_LIBRARY})
add_executable(submission src/main.cpp src/train.cu)
target_compile_features(submission PRIVATE cxx_std_17)
target_link_libraries(submission PRIVATE network)
add_executable(loss_check EXCLUDE_FROM_ALL tests/loss_check.cu)
target_link_libraries(loss_check PRIVATE network)
if(MSVC)
  target_compile_options(loss_check PRIVATE -Xcompiler=/Zc:preprocessor)
endif()
add_executable(step_check EXCLUDE_FROM_ALL tests/step.cpp)
target_compile_features(step_check PRIVATE cxx_std_17)
target_link_libraries(step_check PRIVATE network)
