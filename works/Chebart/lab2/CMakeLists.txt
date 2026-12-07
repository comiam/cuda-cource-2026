cmake_minimum_required(VERSION 3.20)
project(lab2 LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

add_executable(submission src/main.cu src/matmul_gpu.cu src/validation.cu src/cublas_reference.cu
                          src/kernels.cu src/utils.cu)
add_executable(bank_benchmark src/bank_benchmark.cu src/kernels.cu src/utils.cu)

foreach(target submission bank_benchmark)
  target_include_directories(${target} PRIVATE include)
  target_link_libraries(${target} PRIVATE CUDA::cudart)
  set_target_properties(${target} PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17)
endforeach()

target_link_libraries(submission PRIVATE CUDA::cublas)
