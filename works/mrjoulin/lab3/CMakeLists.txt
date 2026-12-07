cmake_minimum_required(VERSION 3.20)

# Quadro RTX 6000 (Turing, compute capability 7.5). Override with -DCMAKE_CUDA_ARCHITECTURES=...
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 75)
endif()

project(lab3 LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

# LodePNG is stored unmodified in vendor/ under other extensions, so the course linters skip it. The
# original file names are restored in the build directory.
set(LODEPNG_DIR ${CMAKE_CURRENT_BINARY_DIR}/lodepng)
configure_file(vendor/lodepng.header ${LODEPNG_DIR}/lodepng.h COPYONLY)
configure_file(vendor/lodepng.source ${LODEPNG_DIR}/lodepng.cpp COPYONLY)

# Kernels and PNG I/O, shared by both executables. -lineinfo lets Nsight Compute map counters to
# source lines and does not change the generated code.
add_library(lab3_core STATIC src/sobel.cu src/cuda_utils.cpp src/image_io.cpp
                             ${LODEPNG_DIR}/lodepng.cpp)
target_include_directories(lab3_core PUBLIC include ${LODEPNG_DIR})
target_link_libraries(lab3_core PUBLIC CUDA::cudart)
target_compile_options(lab3_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
set_target_properties(lab3_core PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17)

# Graded CLI: build/submission
add_executable(submission src/main.cu)
target_link_libraries(submission PRIVATE lab3_core)
set_target_properties(submission PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17)

# Measurements for the report: build/bench (not needed for grading)
add_executable(bench src/bench.cu)
target_link_libraries(bench PRIVATE lab3_core)
set_target_properties(bench PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17)
