cmake_minimum_required(VERSION 3.20)
project(lab3 LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

# STB
configure_file(vendor/stb_image.header ${CMAKE_CURRENT_BINARY_DIR}/stb_image.h COPYONLY)

configure_file(vendor/stb_image_write.source ${CMAKE_CURRENT_BINARY_DIR}/stb_image_write.h COPYONLY)

# Основная программа
add_executable(submission src/main.cu src/kernel.cu)

target_include_directories(submission PRIVATE include ${CMAKE_CURRENT_BINARY_DIR})

set_target_properties(submission PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17)

target_link_libraries(submission PRIVATE CUDA::cudart)

# Бенчмарк
add_executable(benchmark tests/benchmark.cu tests/test.cu tests/timer.cu src/kernel.cu)

target_include_directories(benchmark PRIVATE include)

set_target_properties(benchmark PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17)

target_link_libraries(benchmark PRIVATE CUDA::cudart)

target_compile_options(benchmark PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
