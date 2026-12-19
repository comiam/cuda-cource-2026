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

// Проверка ошибок CUDA Runtime API. Сама проверка — в обычной inline-функции,
// а макрос только подставляет файл и строку вызова. Так в каждом месте
// вызова остаётся один вызов функции, а не развёрнутый if, и функции с
// несколькими CUDA_CHECK подряд (например, Mlp::AllocateBuffers) не
// раздуваются по сложности.
inline void CheckCuda(cudaError_t err, const char* file, int line) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error %s:%d: %s\n", file, line,
                 cudaGetErrorString(err));
    std::exit(1);
  }
}

// Проверка ошибок cuDNN, тем же способом.
inline void CheckCudnn(cudnnStatus_t status, const char* file, int line) {
  if (status != CUDNN_STATUS_SUCCESS) {
    std::fprintf(stderr, "cuDNN error %s:%d: %s\n", file, line,
                 cudnnGetErrorString(status));
    std::exit(1);
  }
}

#define CUDA_CHECK(expr) CheckCuda((expr), __FILE__, __LINE__)
#define CUDNN_CHECK(expr) CheckCudnn((expr), __FILE__, __LINE__)

#endif  // LAB4_COMMON_H_
