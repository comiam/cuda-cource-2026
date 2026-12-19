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
constexpr int kInputDim = 1;
constexpr int kHiddenDim = 16;
constexpr int kOutputDim = 1;

// Все обучаемые параметры лежат в одном плоском массиве d_params подряд:
//   [0 .. 15]  W1 — веса input -> hidden   (по одному числу на нейрон,
//                                           т.к. вход один)
//   [16 .. 31] b1 — смещения hidden
//   [32 .. 47] W2 — веса hidden -> output
//   [48]       b2 — смещение output
// Такое же расположение использует массив градиентов d_grads.
// Благодаря этому обновление SGD — это один проход по 49 числам.
constexpr int kOffsetW1 = 0;
constexpr int kOffsetB1 = kOffsetW1 + kHiddenDim;   // 16
constexpr int kOffsetW2 = kOffsetB1 + kHiddenDim;   // 32
constexpr int kOffsetB2 = kOffsetW2 + kHiddenDim;   // 48
constexpr int kNumParams = kOffsetB2 + kOutputDim;  // 49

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
