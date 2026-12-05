cmake_minimum_required(VERSION 3.20)
project(lab3 LANGUAGES CXX CUDA)

# Библиотека stb (чтение и запись PNG) скачивается при настройке проекта. Версия зафиксирована
# коммитом, чтобы сборка была одинаковой у всех.
include(FetchContent)
FetchContent_Declare(
  stb
  GIT_REPOSITORY https://github.com/nothings/stb.git
  GIT_TAG 6b5799bae8a1fe3792691ef4b72ae26434c3e799)
FetchContent_MakeAvailable(stb)

add_executable(submission src/main.cu src/kernels.cu)
target_include_directories(submission PRIVATE include ${stb_SOURCE_DIR})
set_target_properties(submission PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17)

# Замеры времени. Для сдачи нужна только цель submission.
add_executable(bench tests/bench.cu src/kernels.cu)
target_include_directories(bench PRIVATE include)
set_target_properties(bench PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17)

# Эксперименты: куда уходит время в ядрах.
add_executable(experiments tests/experiments.cu src/kernels.cu)
target_include_directories(experiments PRIVATE include)
set_target_properties(experiments PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17)
