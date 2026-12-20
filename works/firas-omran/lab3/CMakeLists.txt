cmake_minimum_required(VERSION 3.20)
project(lab3 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(PNG_DIR "${CMAKE_CURRENT_BINARY_DIR}/lodepng")
configure_file(vendor/lodepng.header "${PNG_DIR}/lodepng.h" COPYONLY)
configure_file(vendor/lodepng.source "${PNG_DIR}/lodepng.cpp" COPYONLY)

add_library(image_io STATIC src/image.cpp "${PNG_DIR}/lodepng.cpp")
target_include_directories(image_io PRIVATE "${PNG_DIR}")

add_library(sobel STATIC src/sobel.cu)
target_compile_options(sobel PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(submission src/main.cu)
target_link_libraries(submission PRIVATE sobel image_io)

add_executable(lab3_bench src/benchmark.cu)
target_link_libraries(lab3_bench PRIVATE sobel)
