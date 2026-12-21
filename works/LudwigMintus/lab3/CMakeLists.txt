cmake_minimum_required(VERSION 3.20)
project(lab3 LANGUAGES CXX CUDA)

set(LAB3_BLOCK_X
    16
    CACHE STRING "Block width")
set(LAB3_BLOCK_Y
    8
    CACHE STRING "Block height")
option(LAB3_SHARED_BASE "Use the scalar shared-memory baseline" OFF)

set(VENDOR third_party/lodepng)
configure_file(${VENDOR}/lodepng.header lodepng.h COPYONLY)
configure_file(${VENDOR}/lodepng.source lodepng.cpp COPYONLY)
add_executable(submission src/main.cpp src/sobel.cu ${CMAKE_CURRENT_BINARY_DIR}/lodepng.cpp)
target_include_directories(submission PRIVATE include ${CMAKE_CURRENT_BINARY_DIR})
target_compile_features(submission PRIVATE cxx_std_17 cuda_std_17)
target_compile_definitions(submission PRIVATE LAB3_X=${LAB3_BLOCK_X} LAB3_Y=${LAB3_BLOCK_Y}
                                              LAB3_BASE=$<BOOL:${LAB3_SHARED_BASE}>)
target_compile_options(submission PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
