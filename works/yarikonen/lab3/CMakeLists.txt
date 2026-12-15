cmake_minimum_required(VERSION 3.18)
project(lab3 LANGUAGES CXX CUDA)

set(PNG_DIR "${CMAKE_CURRENT_BINARY_DIR}/lodepng")
configure_file(third_party/lodepng/lodepng.header "${PNG_DIR}/lodepng.h" COPYONLY)
configure_file(third_party/lodepng/lodepng.source "${PNG_DIR}/lodepng.cpp" COPYONLY)
add_library(lodepng STATIC "${PNG_DIR}/lodepng.cpp")

add_executable(submission src/main.cpp src/gpu.cu src/kernels.cu)
target_compile_features(submission PRIVATE cxx_std_17)
target_link_libraries(submission PRIVATE lodepng)
set_target_properties(
  submission
  PROPERTIES CUDA_STANDARD 17
             CUDA_STANDARD_REQUIRED ON
             RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/$<0:>")
