// Реализация ядер из kernels.h.
//
// Стиль имён — как в SUBMISSION_CONTRACT.md: PascalCase для ядер и функций,
// snake_case для переменных, фигурные скобки у всех if/for.

#include <cmath>

#include "common.h"
#include "kernels.h"

namespace {

constexpr int threads_per_block = 256;

inline int BlocksFor(int total_threads) {
  return (total_threads + threads_per_block - 1) / threads_per_block;
}

// ---------------------------------------------------------------------
// ReLU и bias
// ---------------------------------------------------------------------

__global__ void ReluForwardKernel(const float* x, float* y, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    float v = x[i];
    y[i] = v > 0.0f ? v : 0.0f;
  }
}

__global__ void ReluBackwardKernel(const float* dy, const float* y, float* dx,
                                   int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    dx[i] = y[i] > 0.0f ? dy[i] : 0.0f;
  }
}

__global__ void AddBiasKernel(float* y, const float* bias, int n_rows,
                              int n_cols) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = n_rows * n_cols;
  if (idx < total) {
    y[idx] += bias[idx % n_cols];
  }
}

// Тот же общий Reduce по столбцам, что и ColumnWeightedSumKernel в Lab 4,
// без row_scale (он там был нужен для dW, здесь dW считает cuBLAS — остаётся
// только сумма по столбцу для bias). blockIdx.y — номер столбца, blockIdx.x
// — номер блока внутри этого столбца (их может быть несколько, если
// n_rows велико). out обязан быть обнулён заранее — каждый блок прибавляет
// свой частичный итог через atomicAdd.
__global__ void ColumnSumKernel(const float* mat, int n_rows, int n_cols,
                                float* out) {
  __shared__ float partial[threads_per_block];

  int col = blockIdx.y;
  int row = blockIdx.x * blockDim.x + threadIdx.x;

  float value = (row < n_rows) ? mat[row * n_cols + col] : 0.0f;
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
// LayerNorm
// ---------------------------------------------------------------------

constexpr int layernorm_threads = 256;

// Один блок на строку. Две редукции по оси признаков в shared memory
// (сумма и сумма квадратов), дальше mean/var/rstd уже в регистрах у всех
// потоков блока (читали общий ssum[0]/ssumsq[0] после __syncthreads).
__global__ void LayerNormForwardKernel(const float* x, const float* gamma,
                                       const float* beta, float* y,
                                       float* mean_cache, float* rstd_cache,
                                       int features, float eps) {
  int row = blockIdx.x;
  const float* xr = x + static_cast<std::size_t>(row) * features;
  float* yr = y + static_cast<std::size_t>(row) * features;

  __shared__ float ssum[layernorm_threads];
  __shared__ float ssumsq[layernorm_threads];

  float sum = 0.0f, sumsq = 0.0f;
  for (int j = threadIdx.x; j < features; j += blockDim.x) {
    float v = xr[j];
    sum += v;
    sumsq += v * v;
  }
  ssum[threadIdx.x] = sum;
  ssumsq[threadIdx.x] = sumsq;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
    if (threadIdx.x < offset) {
      ssum[threadIdx.x] += ssum[threadIdx.x + offset];
      ssumsq[threadIdx.x] += ssumsq[threadIdx.x + offset];
    }
    __syncthreads();
  }

  float mean = ssum[0] / features;
  float var = ssumsq[0] / features - mean * mean;
  float rstd = rsqrtf(var + eps);
  if (threadIdx.x == 0) {
    mean_cache[row] = mean;
    rstd_cache[row] = rstd;
  }

  for (int j = threadIdx.x; j < features; j += blockDim.x) {
    float xhat = (xr[j] - mean) * rstd;
    yr[j] = gamma[j] * xhat + beta[j];
  }
}

// Backward по x. Стандартный вывод LayerNorm (mean(.) ниже — среднее по оси
// признаков для одной строки):
//   dxhat_j = dy_j * gamma_j
//   dx_j    = rstd * (dxhat_j - mean(dxhat) - xhat_j * mean(dxhat * xhat))
// Тот же приём, что и в forward: один блок на строку, редукция сумм
// dxhat и dxhat*xhat в shared memory, затем второй проход пишет dx.
__global__ void LayerNormBackwardInputKernel(const float* dy, const float* x,
                                             const float* gamma,
                                             const float* mean_cache,
                                             const float* rstd_cache, float* dx,
                                             int features) {
  int row = blockIdx.x;
  const float* xr = x + static_cast<std::size_t>(row) * features;
  const float* dyr = dy + static_cast<std::size_t>(row) * features;
  float* dxr = dx + static_cast<std::size_t>(row) * features;
  float mean = mean_cache[row];
  float rstd = rstd_cache[row];

  __shared__ float s_sum_dxhat[layernorm_threads];
  __shared__ float s_sum_dxhat_xhat[layernorm_threads];

  float c1 = 0.0f, c2 = 0.0f;
  for (int j = threadIdx.x; j < features; j += blockDim.x) {
    float xhat = (xr[j] - mean) * rstd;
    float dxhat = dyr[j] * gamma[j];
    c1 += dxhat;
    c2 += dxhat * xhat;
  }
  s_sum_dxhat[threadIdx.x] = c1;
  s_sum_dxhat_xhat[threadIdx.x] = c2;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
    if (threadIdx.x < offset) {
      s_sum_dxhat[threadIdx.x] += s_sum_dxhat[threadIdx.x + offset];
      s_sum_dxhat_xhat[threadIdx.x] += s_sum_dxhat_xhat[threadIdx.x + offset];
    }
    __syncthreads();
  }
  float sum_dxhat = s_sum_dxhat[0];
  float sum_dxhat_xhat = s_sum_dxhat_xhat[0];

  for (int j = threadIdx.x; j < features; j += blockDim.x) {
    float xhat = (xr[j] - mean) * rstd;
    float dxhat = dyr[j] * gamma[j];
    dxr[j] = rstd *
             (dxhat - sum_dxhat / features - xhat * sum_dxhat_xhat / features);
  }
}

// dgamma[j] = sum по батчу (dy_j * xhat_j); dbeta[j] = sum по батчу dy_j.
// Один поток на признак, цикл по строкам батча (батч <= max_batch_size,
// десятки строк — простой цикл дешевле отдельной редукции по N).
__global__ void LayerNormBackwardParamsKernel(const float* dy, const float* x,
                                              const float* mean_cache,
                                              const float* rstd_cache,
                                              float* d_gamma, float* d_beta,
                                              int n_rows, int features) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= features) return;
  float dg = 0.0f, db = 0.0f;
  for (int i = 0; i < n_rows; ++i) {
    std::size_t offset = static_cast<std::size_t>(i) * features + j;
    float xhat = (x[offset] - mean_cache[i]) * rstd_cache[i];
    dg += dy[offset] * xhat;
    db += dy[offset];
  }
  d_gamma[j] = dg;
  d_beta[j] = db;
}

// ---------------------------------------------------------------------
// Softmax + cross-entropy
// ---------------------------------------------------------------------

constexpr int softmax_threads = 128;

__global__ void SoftmaxForwardKernel(const float* logits, const int* labels,
                                     float* probs, float* per_sample_loss,
                                     int classes) {
  int row = blockIdx.x;
  const float* lr = logits + static_cast<std::size_t>(row) * classes;
  float* pr = probs + static_cast<std::size_t>(row) * classes;

  __shared__ float shared[softmax_threads];

  float local_max = -INFINITY;
  for (int j = threadIdx.x; j < classes; j += blockDim.x) {
    local_max = fmaxf(local_max, lr[j]);
  }
  shared[threadIdx.x] = local_max;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
    if (threadIdx.x < offset) {
      shared[threadIdx.x] =
          fmaxf(shared[threadIdx.x], shared[threadIdx.x + offset]);
    }
    __syncthreads();
  }
  float row_max = shared[0];
  __syncthreads();

  float local_sum = 0.0f;
  for (int j = threadIdx.x; j < classes; j += blockDim.x) {
    local_sum += expf(lr[j] - row_max);
  }
  shared[threadIdx.x] = local_sum;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
    if (threadIdx.x < offset) {
      shared[threadIdx.x] += shared[threadIdx.x + offset];
    }
    __syncthreads();
  }
  float log_sum_exp = logf(shared[0]);

  for (int j = threadIdx.x; j < classes; j += blockDim.x) {
    pr[j] = expf(lr[j] - row_max - log_sum_exp);
  }
  if (threadIdx.x == 0) {
    int label = labels[row];
    // = -log(probs[label]), но из log_sum_exp и логита напрямую — устойчивее,
    // чем логарифмировать уже округлённую вероятность.
    per_sample_loss[row] = log_sum_exp - (lr[label] - row_max);
  }
}

__global__ void SoftmaxCeBackwardKernel(const float* probs, const int* labels,
                                        float* dlogits, int n_rows,
                                        int classes) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = n_rows * classes;
  if (idx >= total) return;
  int row = idx / classes;
  int cls = idx % classes;
  float indicator = (cls == labels[row]) ? 1.0f : 0.0f;
  dlogits[idx] = (probs[idx] - indicator) / static_cast<float>(n_rows);
}

// 100 классов — дёшево обойти одним потоком на объект, отдельной редукции
// по классам не требуется. n_rows потоков округляется вверх до целого числа
// блоков по threads_per_block, поэтому часть потоков в последнем блоке
// всегда "лишняя" (row >= n_rows) — без проверки ниже они писали бы в
// predictions за пределами реально переданного батча (и дальше — за
// пределами всего буфера, если n_rows меньше его вместимости).
__global__ void ArgmaxKernel(const float* logits, int* predictions, int n_rows,
                             int classes) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= n_rows) return;
  const float* lr = logits + static_cast<std::size_t>(row) * classes;
  int best = 0;
  float best_val = lr[0];
  for (int j = 1; j < classes; ++j) {
    if (lr[j] > best_val) {
      best_val = lr[j];
      best = j;
    }
  }
  predictions[row] = best;
}

// ---------------------------------------------------------------------
// SGD
// ---------------------------------------------------------------------

__global__ void SgdUpdateKernel(float* params, const float* grads,
                                float* velocity, int n, float lr,
                                float momentum) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = momentum * velocity[i] - lr * grads[i];
    velocity[i] = v;
    params[i] += v;
  }
}

// ---------------------------------------------------------------------
// Scan (Blelloch, work-efficient) + scatter — см. комментарий в kernels.h
// ---------------------------------------------------------------------

__global__ void BuildErrorMaskKernel(const int* predictions, const int* labels,
                                     int* mask, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    mask[i] = (predictions[i] != labels[i]) ? 1 : 0;
  }
}

// Work-efficient exclusive scan внутри одного блока (подъём + спуск от
// корня, та же схема, что разобрана на слайдах "Blelloch. Подъём" / "Спуск
// от корня" в лекции 5). blockDim.x обязан быть степенью двойки.
// gidx >= n (хвост последнего блока верхнего уровня) считается нулём — так
// n не обязан делиться на blockDim.x.
__global__ void BlockScanKernel(const int* in, int* out, int* block_sums,
                                int n) {
  extern __shared__ int temp[];
  int tid = threadIdx.x;
  int gidx = blockIdx.x * blockDim.x + tid;
  temp[tid] = (gidx < n) ? in[gidx] : 0;
  __syncthreads();

  int offset = 1;
  for (int d = blockDim.x >> 1; d > 0; d >>= 1) {
    __syncthreads();
    if (tid < d) {
      int ai = offset * (2 * tid + 1) - 1;
      int bi = offset * (2 * tid + 2) - 1;
      temp[bi] += temp[ai];
    }
    offset *= 2;
  }

  if (tid == 0) {
    block_sums[blockIdx.x] = temp[blockDim.x - 1];
    temp[blockDim.x - 1] = 0;  // корень сбрасываем перед спуском
  }

  for (int d = 1; d < static_cast<int>(blockDim.x); d *= 2) {
    offset >>= 1;
    __syncthreads();
    if (tid < d) {
      int ai = offset * (2 * tid + 1) - 1;
      int bi = offset * (2 * tid + 2) - 1;
      int t = temp[ai];
      temp[ai] = temp[bi];
      temp[bi] += t;
    }
  }
  __syncthreads();

  if (gidx < n) out[gidx] = temp[tid];
}

__global__ void AddBlockOffsetsKernel(int* out, const int* block_offsets,
                                      int n) {
  int gidx = blockIdx.x * blockDim.x + threadIdx.x;
  if (gidx < n) {
    out[gidx] += block_offsets[blockIdx.x];
  }
}

__global__ void ScatterErrorIndicesKernel(const int* mask, const int* scanned,
                                          const int* original_indices,
                                          int* out_indices, int n) {
  int gidx = blockIdx.x * blockDim.x + threadIdx.x;
  if (gidx < n && mask[gidx]) {
    out_indices[scanned[gidx]] = original_indices[gidx];
  }
}

}  // namespace

void LaunchReluForward(const float* x, float* y, int count) {
  ReluForwardKernel<<<BlocksFor(count), threads_per_block>>>(x, y, count);
}

void LaunchReluBackward(const float* dy, const float* y, float* dx, int count) {
  ReluBackwardKernel<<<BlocksFor(count), threads_per_block>>>(dy, y, dx, count);
}

void LaunchAddBias(float* y, const float* bias, int n_rows, int n_cols) {
  int total = n_rows * n_cols;
  AddBiasKernel<<<BlocksFor(total), threads_per_block>>>(y, bias, n_rows,
                                                         n_cols);
}

void LaunchColumnSum(const float* mat, int n_rows, int n_cols, float* out) {
  dim3 grid(BlocksFor(n_rows), n_cols);
  ColumnSumKernel<<<grid, threads_per_block>>>(mat, n_rows, n_cols, out);
}

void LaunchLayerNormForward(const float* x, const float* gamma,
                            const float* beta, float* y, float* mean_cache,
                            float* rstd_cache, int n_rows, int features,
                            float eps) {
  LayerNormForwardKernel<<<n_rows, layernorm_threads>>>(
      x, gamma, beta, y, mean_cache, rstd_cache, features, eps);
}

void LaunchLayerNormBackwardInput(const float* dy, const float* x,
                                  const float* gamma, const float* mean_cache,
                                  const float* rstd_cache, float* dx,
                                  int n_rows, int features) {
  LayerNormBackwardInputKernel<<<n_rows, layernorm_threads>>>(
      dy, x, gamma, mean_cache, rstd_cache, dx, features);
}

void LaunchLayerNormBackwardParams(const float* dy, const float* x,
                                   const float* mean_cache,
                                   const float* rstd_cache, float* d_gamma,
                                   float* d_beta, int n_rows, int features) {
  LayerNormBackwardParamsKernel<<<BlocksFor(features), threads_per_block>>>(
      dy, x, mean_cache, rstd_cache, d_gamma, d_beta, n_rows, features);
}

void LaunchSoftmaxForward(const float* logits, const int* labels, float* probs,
                          float* per_sample_loss, int n_rows, int classes) {
  SoftmaxForwardKernel<<<n_rows, softmax_threads>>>(logits, labels, probs,
                                                    per_sample_loss, classes);
}

void LaunchSoftmaxCeBackward(const float* probs, const int* labels,
                             float* dlogits, int n_rows, int classes) {
  int total = n_rows * classes;
  SoftmaxCeBackwardKernel<<<BlocksFor(total), threads_per_block>>>(
      probs, labels, dlogits, n_rows, classes);
}

void LaunchArgmax(const float* logits, int* predictions, int n_rows,
                  int classes) {
  ArgmaxKernel<<<BlocksFor(n_rows), threads_per_block>>>(logits, predictions,
                                                         n_rows, classes);
}

void LaunchSgdUpdate(float* params, const float* grads, float* velocity, int n,
                     float lr, float momentum) {
  SgdUpdateKernel<<<BlocksFor(n), threads_per_block>>>(params, grads, velocity,
                                                       n, lr, momentum);
}

void LaunchBuildErrorMask(const int* predictions, const int* labels, int* mask,
                          int n) {
  BuildErrorMaskKernel<<<BlocksFor(n), threads_per_block>>>(predictions, labels,
                                                            mask, n);
}

void LaunchBlockScan(const int* in, int* out, int* block_sums, int n,
                     int blocks, int threads) {
  BlockScanKernel<<<blocks, threads, threads * sizeof(int)>>>(in, out,
                                                              block_sums, n);
}

void LaunchAddBlockOffsets(int* out, const int* block_offsets, int n,
                           int threads) {
  // blocks считаем от переданного threads, а не от threads_per_block —
  // сетка обязана совпасть с сеткой уровня-0 BlockScanKernel, которая могла
  // быть запущена с любым (своим) числом потоков на блок.
  int blocks = (n + threads - 1) / threads;
  AddBlockOffsetsKernel<<<blocks, threads>>>(out, block_offsets, n);
}

void LaunchScatterErrorIndices(const int* mask, const int* scanned,
                               const int* original_indices, int* out_indices,
                               int n, int threads) {
  int blocks = (n + threads - 1) / threads;
  ScatterErrorIndicesKernel<<<blocks, threads>>>(
      mask, scanned, original_indices, out_indices, n);
}

// ---------------------------------------------------------------------
// CollectErrorIndices — оркестровка всех шагов Scan+scatter за один вызов
// ---------------------------------------------------------------------

namespace {

inline int NextPowerOfTwo(int v) {
  int p = 1;
  while (p < v) p *= 2;
  return p;
}

}  // namespace

int CollectErrorIndices(const int* predictions, const int* labels,
                        const int* original_indices, int n, int* out_indices) {
  if (n == 0) return 0;

  const int level0_threads = threads_per_block;  // 256
  int level0_blocks = (n + level0_threads - 1) / level0_threads;
  // Уровень 1 сканирует суммы level0_blocks блоков одним-единственным
  // блоком — для этого ему нужно хотя бы level0_blocks потоков, округлённых
  // вверх до степени двойки (BlockScanKernel предполагает blockDim.x -
  // степень двойки).
  int level1_threads = NextPowerOfTwo(level0_blocks);

  int* d_mask = nullptr;
  int* d_scanned = nullptr;
  int* d_block_sums = nullptr;
  int* d_block_sums_scanned = nullptr;
  int* d_block_sums_total = nullptr;  // сумма сумм — здесь не нужна, но API
                                      // BlockScanKernel всегда её пишет
  CUDA_CHECK(cudaMalloc(&d_mask, n * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_scanned, n * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_block_sums, level0_blocks * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_block_sums_scanned, level0_blocks * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_block_sums_total, sizeof(int)));

  LaunchBuildErrorMask(predictions, labels, d_mask, n);
  LaunchBlockScan(d_mask, d_scanned, d_block_sums, n, level0_blocks,
                  level0_threads);
  // Уровень 1: один блок, сканирует d_block_sums целиком — поэтому n
  // здесь level0_blocks, а не исходный n.
  LaunchBlockScan(d_block_sums, d_block_sums_scanned, d_block_sums_total,
                  level0_blocks, /*blocks=*/1, level1_threads);
  LaunchAddBlockOffsets(d_scanned, d_block_sums_scanned, n, level0_threads);
  LaunchScatterErrorIndices(d_mask, d_scanned, original_indices, out_indices, n,
                            level0_threads);

  int last_mask = 0, last_scanned = 0;
  CUDA_CHECK(cudaMemcpy(&last_mask, d_mask + (n - 1), sizeof(int),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&last_scanned, d_scanned + (n - 1), sizeof(int),
                        cudaMemcpyDeviceToHost));

  cudaFree(d_mask);
  cudaFree(d_scanned);
  cudaFree(d_block_sums);
  cudaFree(d_block_sums_scanned);
  cudaFree(d_block_sums_total);

  return last_scanned + last_mask;
}