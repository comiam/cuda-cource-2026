cmake_minimum_required(VERSION 3.18)
project(lab5 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

find_package(CUDAToolkit REQUIRED)

# Официального find_package(cuDNN) в CMake нет — ищем заголовок и
# библиотеку руками, с теми же подсказками, что и в Lab 4 (путь из
# CUDAToolkit, переменные окружения CUDNN_PATH/CONDA_PREFIX на случай,
# если cuDNN стоит отдельно от основного CUDA Toolkit).
find_path(CUDNN_INCLUDE_DIR cudnn.h
        HINTS ${CUDAToolkit_INCLUDE_DIRS} $ENV{CUDNN_PATH} $ENV{CONDA_PREFIX}
        PATH_SUFFIXES include)
find_library(CUDNN_LIBRARY cudnn
        HINTS ${CUDAToolkit_LIBRARY_DIR} $ENV{CUDNN_PATH} $ENV{CONDA_PREFIX}
        PATH_SUFFIXES lib lib64 lib/x64)

# pip-пакет nvidia-cudnn-cu12 кладёт только версионированный файл
# (libcudnn.so.9, без симлинка libcudnn.so без номера) — find_library его
# не видит, ищем такой файл сами через file(GLOB).
if(NOT CUDNN_LIBRARY)
  file(GLOB CUDNN_LIBRARY_CANDIDATES
          "$ENV{CUDNN_PATH}/lib/libcudnn.so*"
          "$ENV{CUDNN_PATH}/lib64/libcudnn.so*"
          "$ENV{CONDA_PREFIX}/lib/libcudnn.so*")
  if(CUDNN_LIBRARY_CANDIDATES)
    list(GET CUDNN_LIBRARY_CANDIDATES 0 CUDNN_LIBRARY)
  endif()
endif()

if(NOT CUDNN_INCLUDE_DIR OR NOT CUDNN_LIBRARY)
  message(FATAL_ERROR "cuDNN не найден. Задайте переменную окружения CUDNN_PATH "
          "с путём установки cuDNN (каталоги include/ и lib64/).")
endif()

add_library(lab5_core STATIC
        src/kernels.cu
        src/conv_block.cu
        src/cifar100_data.cu
        src/model.cu
)
target_include_directories(lab5_core PUBLIC include ${CUDNN_INCLUDE_DIR})
target_link_libraries(lab5_core PUBLIC CUDA::cudart CUDA::cublas ${CUDNN_LIBRARY})
set_target_properties(lab5_core PROPERTIES
        CXX_STANDARD 17
        CUDA_STANDARD 17
        CUDA_SEPARABLE_COMPILATION ON
)

# Цель должна называться submission (контракт курса, SUBMISSION_CONTRACT.md):
# собранная программа обязана оказаться в build/submission.
add_executable(submission src/main.cu)
target_link_libraries(submission PRIVATE lab5_core)
set_target_properties(submission PROPERTIES
        CXX_STANDARD 17
        CUDA_STANDARD 17
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
)

# Готовит дамп (батч/логиты/градиенты) для сверки с библиотечным (PyTorch)
# эталоном — см. tools/verify_vs_pytorch.cu и tools/compare_with_pytorch.py,
# README "Как проверить модель".
add_executable(verify_vs_pytorch tools/verify_vs_pytorch.cu)
target_link_libraries(verify_vs_pytorch PRIVATE lab5_core)
set_target_properties(verify_vs_pytorch PROPERTIES
        CXX_STANDARD 17
        CUDA_STANDARD 17
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
)

# Отдельный замер производительности Scan/compaction (CollectErrorIndices)
# без модели вообще — задание отдельно требует измерить scan/compaction в
# стороне от forward/backward, не только проверить корректность (это уже
# есть в test_scan). Не нужен ни cuDNN, ни cuBLAS — та же причина, что и у
# тестов ниже.
add_executable(bench_scan tools/bench_scan.cu src/kernels.cu)
target_include_directories(bench_scan PRIVATE include ${CUDNN_INCLUDE_DIR})
target_link_libraries(bench_scan PRIVATE CUDA::cudart)
set_target_properties(bench_scan PROPERTIES
        CXX_STANDARD 17
        CUDA_STANDARD 17
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
)

# Тесты собственных ядер (LayerNorm, softmax+CE, Scan) — не нужны ни cuDNN,
# ни cuBLAS, поэтому линкуются напрямую на src/kernels.cu, а не на
# lab5_core, чтобы при желании их можно было собрать даже без cuDNN.
foreach(test_name test_layernorm test_softmax_ce test_scan)
  add_executable(${test_name} tests/${test_name}.cu src/kernels.cu)
  # kernels.h тянет common.h, а он — cudnn.h/cublas_v2.h (CUDA_CHECK и
  # соседние макросы объявлены рядом со всеми тремя проверками разом), так
  # что путь к cuDNN нужен и здесь, хотя сами тесты cuDNN не вызывают.
  target_include_directories(${test_name} PRIVATE include ${CUDNN_INCLUDE_DIR})
  target_link_libraries(${test_name} PRIVATE CUDA::cudart)
  set_target_properties(${test_name} PROPERTIES
          CXX_STANDARD 17
          CUDA_STANDARD 17
          RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
  )
endforeach()