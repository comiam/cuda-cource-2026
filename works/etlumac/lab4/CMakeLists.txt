cmake_minimum_required(VERSION 3.20)
project(lab4 LANGUAGES CXX CUDA)

# Архитектуру GPU и стандарт CUDA Toolkit подберите под своё оборудование (см. README.md, раздел
# "Окружение"). Если CMAKE_CUDA_ARCHITECTURES не задан явно при вызове cmake, используем "native" —
# компилятор сам подставит архитектуру видимого GPU.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

find_package(CUDAToolkit REQUIRED)

# В CMake нет встроенного find_package для cuDNN, поэтому ищем заголовок и библиотеку сами. Если
# cuDNN стоит не в стандартном месте вашего кластера, подскажите cmake путь явно: cmake -S . -B
# build -DCUDNN_INCLUDE_DIR=/path/to/include \ -DCUDNN_LIBRARY=/path/to/libcudnn.so
find_path(
  CUDNN_INCLUDE_DIR cudnn.h
  HINTS ${CUDAToolkit_INCLUDE_DIRS} $ENV{CUDNN_PATH} $ENV{CONDA_PREFIX}
  PATH_SUFFIXES include)
find_library(
  CUDNN_LIBRARY cudnn
  HINTS ${CUDAToolkit_LIBRARY_DIR} $ENV{CUDNN_PATH} $ENV{CONDA_PREFIX}
  PATH_SUFFIXES lib lib64)
if(NOT CUDNN_INCLUDE_DIR OR NOT CUDNN_LIBRARY)
  message(FATAL_ERROR "cuDNN не найден. Укажите -DCUDNN_INCLUDE_DIR=... и "
                      "-DCUDNN_LIBRARY=... вручную.")
endif()

# Основная цель, как того требует SUBMISSION_CONTRACT.md: собранная программа должна оказаться в
# build/submission.
add_executable(submission src/main.cu src/kernels.cu src/mlp.cu)
target_include_directories(submission PRIVATE include ${CUDNN_INCLUDE_DIR})
set_target_properties(
  submission
  PROPERTIES CXX_STANDARD 17
             CUDA_STANDARD 17
             RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
target_link_libraries(submission PRIVATE CUDA::cudart ${CUDNN_LIBRARY})

# Необязательная цель: небольшая проверка своего GPU Reduce на краевых случаях (один элемент,
# неполный блок, несколько блоков, случайные данные) — см. задание, раздел "Как проверить обучение".
# Не требуется проверкой CI, собирается и запускается только локально, по желанию: cmake --build
# build --target test_reduce ./build/test_reduce
add_executable(test_reduce tests/test_reduce.cu src/kernels.cu)
target_include_directories(test_reduce PRIVATE include ${CUDNN_INCLUDE_DIR})
set_target_properties(test_reduce PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17)
target_link_libraries(test_reduce PRIVATE CUDA::cudart)
