#include <cuda_runtime.h>
#include <math_constants.h>

#include "batch.h"
#include "kernels.h"
#include "utils.h"

namespace {

constexpr float LAYER_NORM_EPSILON = 1e-5f;

__device__ float BlockSum(float value, float* shared) {
  const int lane = threadIdx.x;
  shared[lane] = value;
  __syncthreads();

  for (int stride = ROW_BLOCK_SIZE / 2; stride > 0; stride /= 2) {
    if (lane < stride) {
      shared[lane] += shared[lane + stride];
    }
    __syncthreads();
  }

  const float sum = shared[0];
  // Все потоки читают результат до переиспользования shared.
  __syncthreads();
  return sum;
}

__device__ float BlockMax(float value, float* shared) {
  const int lane = threadIdx.x;
  shared[lane] = value;
  __syncthreads();

  for (int stride = ROW_BLOCK_SIZE / 2; stride > 0; stride /= 2) {
    if (lane < stride) {
      shared[lane] = fmaxf(shared[lane], shared[lane + stride]);
    }
    __syncthreads();
  }

  const float maximum = shared[0];
  __syncthreads();
  return maximum;
}

}  // namespace

__global__ void ReluForward(float* d_values, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n && d_values[idx] < 0.0f) {
    d_values[idx] = 0.0f;
  }
}

__global__ void ReluBackward(const float* d_values, float* d_gradients, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Для положительных активаций градиент уже лежит на месте.
  if (idx < n && d_values[idx] <= 0.0f) {
    d_gradients[idx] = 0.0f;
  }
}

__global__ void SgdUpdate(float* d_parameters, const float* d_gradients, int n,
                          float learning_rate) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    d_parameters[idx] -= learning_rate * d_gradients[idx];
  }
}

__global__ void LayerNormForward(const float* d_inputs, const float* d_gamma,
                                 const float* d_beta, float* d_normalized,
                                 float* d_inverse_stddev, float* d_outputs,
                                 int features) {
  __shared__ float shared[ROW_BLOCK_SIZE];
  const int row = blockIdx.x * features;

  // На 512 признаках поток t читает t, t+128, t+256 и t+384.
  // В каждом проходе соседние потоки обращаются к соседним адресам.
  float sum = 0.0f;
  for (int idx = threadIdx.x; idx < features; idx += ROW_BLOCK_SIZE) {
    sum += d_inputs[row + idx];
  }
  const float mean = BlockSum(sum, shared) / features;

  // Второй проход избегает вычитания двух больших моментов в FP32.
  float squared = 0.0f;
  for (int idx = threadIdx.x; idx < features; idx += ROW_BLOCK_SIZE) {
    const float centered = d_inputs[row + idx] - mean;
    squared += centered * centered;
  }
  const float inverse_stddev =
      rsqrtf(BlockSum(squared, shared) / features + LAYER_NORM_EPSILON);
  if (threadIdx.x == 0) {
    d_inverse_stddev[blockIdx.x] = inverse_stddev;
  }

  for (int idx = threadIdx.x; idx < features; idx += ROW_BLOCK_SIZE) {
    const float normalized = (d_inputs[row + idx] - mean) * inverse_stddev;
    d_normalized[row + idx] = normalized;
    d_outputs[row + idx] = normalized * d_gamma[idx] + d_beta[idx];
  }
}

__global__ void LayerNormBackward(const float* d_gradients,
                                  const float* d_normalized,
                                  const float* d_inverse_stddev,
                                  const float* d_gamma,
                                  float* d_input_gradients, int features) {
  __shared__ float shared[ROW_BLOCK_SIZE];
  const int row = blockIdx.x * features;

  // Для градиента входа нужны два средних по строке. Первое учитывает
  // производную среднего, второе — зависимость дисперсии от входа.
  float sum = 0.0f;
  float weighted_sum = 0.0f;
  for (int idx = threadIdx.x; idx < features; idx += ROW_BLOCK_SIZE) {
    const float gradient = d_gradients[row + idx] * d_gamma[idx];
    sum += gradient;
    weighted_sum += gradient * d_normalized[row + idx];
  }
  const float mean = BlockSum(sum, shared) / features;
  const float weighted_mean = BlockSum(weighted_sum, shared) / features;

  for (int idx = threadIdx.x; idx < features; idx += ROW_BLOCK_SIZE) {
    const float gradient = d_gradients[row + idx] * d_gamma[idx];
    d_input_gradients[row + idx] =
        d_inverse_stddev[blockIdx.x] *
        (gradient - mean - d_normalized[row + idx] * weighted_mean);
  }
}

__global__ void LayerNormParameterGradients(const float* d_gradients,
                                            const float* d_normalized,
                                            float* d_gamma_gradients,
                                            float* d_beta_gradients,
                                            int batch_size, int features,
                                            bool accumulate) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= features) {
    return;
  }

  // Соседние потоки суммируют соседние признаки по всем строкам батча.
  float gamma_gradient = 0.0f;
  float beta_gradient = 0.0f;
  for (int item = 0; item < batch_size; ++item) {
    const int offset = item * features + idx;
    gamma_gradient += d_gradients[offset] * d_normalized[offset];
    beta_gradient += d_gradients[offset];
  }
  if (accumulate) {
    gamma_gradient += d_gamma_gradients[idx];
    beta_gradient += d_beta_gradients[idx];
  }
  d_gamma_gradients[idx] = gamma_gradient;
  d_beta_gradients[idx] = beta_gradient;
}

__global__ void SoftmaxCrossEntropy(const float* d_logits, const int* d_labels,
                                    float* d_probabilities,
                                    float* d_logit_gradients,
                                    int* d_predictions, int* d_error_mask,
                                    BatchMetrics* d_metrics,
                                    int effective_size) {
  __shared__ float shared[ROW_BLOCK_SIZE];
  const int col = threadIdx.x;
  const int row = blockIdx.x;
  const int offset = row * CLASS_COUNT;
  const int label = d_labels[row];

  // Потоки 100–127 участвуют в барьерах. Для максимума они дают −∞,
  // для суммы экспонент — ноль. После сдвига все экспоненты не больше 1.
  const float logit =
      col < CLASS_COUNT ? d_logits[offset + col] : -CUDART_INF_F;
  const float maximum = BlockMax(logit, shared);
  const float exponential = col < CLASS_COUNT ? expf(logit - maximum) : 0.0f;
  const float sum = BlockSum(exponential, shared);

  if (col < CLASS_COUNT) {
    const float probability = exponential / sum;
    if (d_probabilities != nullptr) {
      d_probabilities[offset + col] = probability;
    }
    if (d_logit_gradients != nullptr) {
      d_logit_gradients[offset + col] =
          (probability - (col == label)) / effective_size;
    }
  }

  // При равенстве логитов выбираем меньший индекс класса.
  const int prediction = -static_cast<int>(BlockMax(
      col < CLASS_COUNT && logit == maximum ? -col : -CLASS_COUNT, shared));
  if (col == 0) {
    d_predictions[row] = prediction;
    if (d_error_mask != nullptr) {
      d_error_mask[row] = prediction != label;
    }
    // Считаем loss по логитам. В FP32 вероятность верного класса
    // может округлиться до нуля ещё до вычисления логарифма.
    atomicAdd(&d_metrics->loss_sum,
              (maximum - d_logits[offset + label]) + logf(sum));
    atomicAdd(&d_metrics->correct, static_cast<int>(prediction == label));
  }
}
