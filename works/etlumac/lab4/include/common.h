// Общие вещи: проверка ошибок CUDA/cuDNN и размеры сети.
//
// Архитектура сети всегда одна и та же: 1 -> 16 -> 1 (см. задание Lab 4),
// поэтому размеры задаём константами, а не параметрами командной строки.
#ifndef LAB4_COMMON_H_
#define LAB4_COMMON_H_

#include <cuda_runtime.h>
#include <cudnn.h>

#include <cstdio>
#include <cstdlib>

// Размеры слоёв. Входной и выходной — по одному числу (x и y = sin(x)),
// скрытый слой — 16 нейронов, как предложено в задании.
constexpr int input_dim = 1;
constexpr int hidden_dim = 16;
constexpr int output_dim = 1;

// Все обучаемые параметры лежат в одном плоском массиве d_params подряд:
//   [0 .. 15]  W1 — веса input -> hidden   (по одному числу на нейрон,
//                                           т.к. вход один)
//   [16 .. 31] b1 — смещения hidden
//   [32 .. 47] W2 — веса hidden -> output
//   [48]       b2 — смещение output
// Такое же расположение использует массив градиентов d_grads.
// Благодаря этому обновление SGD — это один проход по 49 числам.
constexpr int offset_w1 = 0;
constexpr int offset_b1 = offset_w1 + hidden_dim;   // 16
constexpr int offset_w2 = offset_b1 + hidden_dim;   // 32
constexpr int offset_b2 = offset_w2 + hidden_dim;   // 48
constexpr int num_params = offset_b2 + output_dim;  // 49

// Проверка ошибок CUDA Runtime API. Используем макрос, чтобы в сообщении
// об ошибке сразу было видно файл и строку вызова.
#define CUDA_CHECK(expr)                                                 \
  do {                                                                   \
    cudaError_t err_ = (expr);                                           \
    if (err_ != cudaSuccess) {                                           \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
                   cudaGetErrorString(err_));                            \
      std::exit(1);                                                      \
    }                                                                    \
  } while (0)

// Проверка ошибок cuDNN, тем же способом.
#define CUDNN_CHECK(expr)                                                 \
  do {                                                                    \
    cudnnStatus_t status_ = (expr);                                       \
    if (status_ != CUDNN_STATUS_SUCCESS) {                                \
      std::fprintf(stderr, "cuDNN error %s:%d: %s\n", __FILE__, __LINE__, \
                   cudnnGetErrorString(status_));                         \
      std::exit(1);                                                       \
    }                                                                     \
  } while (0)

#endif  // LAB4_COMMON_H_