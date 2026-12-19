// Реализация ядер из kernels.h.
//
// Стиль имён — как в SUBMISSION_CONTRACT.md: PascalCase для ядер и функций,
// snake_case для переменных, фигурные скобки у всех if/for.

#include <cuda_runtime.h>

#include "common.h"
#include "kernels.h"

namespace {

constexpr int threads_per_block = 256;

inline int BlocksFor(int total_threads) {
  return (total_threads + threads_per_block - 1) / threads_per_block;
}

// ---------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------

__global__ void Linear1ForwardKernel(const float* x, const float* w1,
                                     const float* b1, int n_rows,
                                     int hidden_dim, float* z1) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = n_rows * hidden_dim;
  if (idx < total) {
    int row = idx / hidden_dim;
    int col = idx % hidden_dim;
    z1[idx] = x[row] * w1[col] + b1[col];
  }
}

__global__ void Linear2ForwardKernel(const float* a1, const float* w2,
                                     const float* b2, int n_rows,
                                     int hidden_dim, float* y) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < n_rows) {
    float acc = 0.0f;
    for (int h = 0; h < hidden_dim; ++h) {
      acc += a1[row * hidden_dim + h] * w2[h];
    }
    y[row] = acc + b2[0];
  }
}

// ---------------------------------------------------------------------
// Backward: поэлементные (Map) части
// ---------------------------------------------------------------------

__global__ void OutputGradKernel(const float* y_hat, const float* y_true,
                                 int n_rows, float* d_out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n_rows) {
    d_out[i] = (2.0f / static_cast<float>(n_rows)) * (y_hat[i] - y_true[i]);
  }
}

__global__ void HiddenGradKernel(const float* d_out, const float* w2,
                                 int n_rows, int hidden_dim, float* d_a1) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = n_rows * hidden_dim;
  if (idx < total) {
    int row = idx / hidden_dim;
    int col = idx % hidden_dim;
    d_a1[idx] = d_out[row] * w2[col];
  }
}

// Сумма по столбцу — общий Reduce с опциональным поэлементным умножением,
// применённый сразу к n_cols независимым столбцам. На каждый столбец может
// уйти несколько блоков (если n_rows велико): blockIdx.y — номер столбца,
// blockIdx.x — номер блока внутри этого столбца. Каждый блок сводит свою
// часть строк в shared memory, а затем
// один раз прибавляет свой итог в out[col] через atomicAdd — поэтому
// out[col] должен быть заранее обнулён вызывающим кодом.
//
// При n_cols == 1 это ровно обычная редукция "список чисел -> одно число"
// (используется для db2).
__global__ void ColumnWeightedSumKernel(const float* mat, int n_rows,
                                        int n_cols, const float* row_scale,
                                        float* out) {
  __shared__ float partial[threads_per_block];

  int col = blockIdx.y;
  int row = blockIdx.x * blockDim.x + threadIdx.x;

  float value = 0.0f;
  if (row < n_rows) {
    value = mat[row * n_cols + col];
    if (row_scale != nullptr) {
      value *= row_scale[row];
    }
  }
  partial[threadIdx.x] = value;
  __syncthreads();

  for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
    if (threadIdx.x < offset) {
      partial[threadIdx.x] += partial[threadIdx.x + offset];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    atomicAdd(&out[col], partial[0]);
  }
}

// ---------------------------------------------------------------------
// SGD
// ---------------------------------------------------------------------

__global__ void SgdUpdateKernel(float* param, const float* grad, int n,
                                float lr) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    param[i] -= lr * grad[i];
  }
}

// вычисление квадрата ошибки (Map) и свёртку суммы (Reduce) в одно
// ядро: экономит один проход по памяти и один временный буфер.
__global__ void SquaredErrorReduceKernel(const float* y_hat,
                                         const float* y_true, int n,
                                         float* result) {
  __shared__ float partial[threads_per_block];

  int tid = threadIdx.x;
  int idx = blockIdx.x * blockDim.x + tid;

  float value = 0.0f;
  if (idx < n) {
    float diff = y_hat[idx] - y_true[idx];
    value = diff * diff;
  }
  partial[tid] = value;
  __syncthreads();

  for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
    if (tid < offset) {
      partial[tid] += partial[tid + offset];
    }
    __syncthreads();
  }

  if (tid == 0) {
    atomicAdd(result, partial[0]);
  }
}

}  // namespace

void LaunchLinear1Forward(const float* x, const float* w1, const float* b1,
                          int n_rows, float* z1) {
  int total = n_rows * hidden_dim;
  Linear1ForwardKernel<<<BlocksFor(total), threads_per_block>>>(
      x, w1, b1, n_rows, hidden_dim, z1);
}

void LaunchLinear2Forward(const float* a1, const float* w2, const float* b2,
                          int n_rows, float* y) {
  Linear2ForwardKernel<<<BlocksFor(n_rows), threads_per_block>>>(
      a1, w2, b2, n_rows, hidden_dim, y);
}

void LaunchOutputGrad(const float* y_hat, const float* y_true, int n_rows,
                      float* d_out) {
  OutputGradKernel<<<BlocksFor(n_rows), threads_per_block>>>(y_hat, y_true,
                                                             n_rows, d_out);
}

void LaunchHiddenGrad(const float* d_out, const float* w2, int n_rows,
                      float* d_a1) {
  int total = n_rows * hidden_dim;
  HiddenGradKernel<<<BlocksFor(total), threads_per_block>>>(d_out, w2, n_rows,
                                                            hidden_dim, d_a1);
}

void LaunchColumnWeightedSum(const float* mat, int n_rows, int n_cols,
                             const float* row_scale, float* out) {
  // Сетка блоков двумерная: по оси x — блоки внутри одного столбца (сколько
  // нужно, чтобы покрыть n_rows строк), по оси y — сами столбцы (n_cols).
  dim3 grid(BlocksFor(n_rows), n_cols);
  ColumnWeightedSumKernel<<<grid, threads_per_block>>>(mat, n_rows, n_cols,
                                                       row_scale, out);
}

void LaunchSgdUpdate(float* param, const float* grad, int n, float lr) {
  SgdUpdateKernel<<<BlocksFor(n), threads_per_block>>>(param, grad, n, lr);
}

void LaunchSquaredErrorReduce(const float* y_hat, const float* y_true, int n,
                              float* result) {
  SquaredErrorReduceKernel<<<BlocksFor(n), threads_per_block>>>(y_hat, y_true,
                                                                n, result);
}