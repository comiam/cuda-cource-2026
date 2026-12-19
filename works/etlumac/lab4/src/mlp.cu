#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "kernels.h"
#include "mlp.h"

Mlp::Mlp(int max_batch) : max_batch_(max_batch) {
  CUDA_CHECK(cudaMalloc(&d_params_, kNumParams * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_grads_, kNumParams * sizeof(float)));

  CUDA_CHECK(cudaMalloc(&d_z1_, max_batch_ * kHiddenDim * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_a1_, max_batch_ * kHiddenDim * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_dout_, max_batch_ * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_da1_, max_batch_ * kHiddenDim * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_dz1_, max_batch_ * kHiddenDim * sizeof(float)));

  CUDA_CHECK(cudaMalloc(&d_reduce_result_, sizeof(float)));

  CUDNN_CHECK(cudnnCreate(&handle_));
  CUDNN_CHECK(cudnnCreateTensorDescriptor(&hidden_desc_));
  CUDNN_CHECK(cudnnCreateActivationDescriptor(&act_desc_));
  CUDNN_CHECK(cudnnSetActivationDescriptor(
      act_desc_, CUDNN_ACTIVATION_TANH,
      CUDNN_NOT_PROPAGATE_NAN,  // технический флаг поведения при NaN на входе,
                                // обязательно передавать
      /*coef=*/0.0));
}

Mlp::~Mlp() {
  cudnnDestroyActivationDescriptor(act_desc_);
  cudnnDestroyTensorDescriptor(hidden_desc_);
  cudnnDestroy(handle_);

  cudaFree(d_reduce_result_);
  cudaFree(d_dz1_);
  cudaFree(d_da1_);
  cudaFree(d_dout_);
  cudaFree(d_a1_);
  cudaFree(d_z1_);
  cudaFree(d_grads_);
  cudaFree(d_params_);
}

void Mlp::SetHiddenDescriptor(int n_rows) {
  // NCHW с N = n_rows, C = kHiddenDim, H = W = 1: обычный 2D-тензор
  // "батч x признаки", представленный как cuDNN-тензор.
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(hidden_desc_, CUDNN_TENSOR_NCHW,
                                         CUDNN_DATA_FLOAT, n_rows, kHiddenDim,
                                         1, 1));
}

void Mlp::InitRandom(unsigned seed) {
  // Инициализация, seed делает запуск воспроизводимым.
  std::mt19937 rng(seed);

  std::vector<float> h_params(kNumParams, 0.0f);

  float limit1 = 1.0f / std::sqrt(static_cast<float>(kInputDim));
  std::uniform_real_distribution<float> dist1(-limit1, limit1);
  for (int h = 0; h < kHiddenDim; ++h) {
    h_params[kOffsetW1 + h] = dist1(rng);
    h_params[kOffsetB1 + h] = 0.0f;
  }

  float limit2 = 1.0f / std::sqrt(static_cast<float>(kHiddenDim));
  std::uniform_real_distribution<float> dist2(-limit2, limit2);
  for (int h = 0; h < kHiddenDim; ++h) {
    h_params[kOffsetW2 + h] = dist2(rng);
  }
  h_params[kOffsetB2] = 0.0f;

  CUDA_CHECK(cudaMemcpy(d_params_, h_params.data(), kNumParams * sizeof(float),
                        cudaMemcpyHostToDevice));
}

void Mlp::Forward(const float* d_x, int n_rows, float* d_y_hat) {
  const float* w1 = d_params_ + kOffsetW1;
  const float* b1 = d_params_ + kOffsetB1;
  const float* w2 = d_params_ + kOffsetW2;
  const float* b2 = d_params_ + kOffsetB2;

  // Z1 = x * W1 + b1  (свой Map-кернел, см. kernels.cu)
  LaunchLinear1Forward(d_x, w1, b1, n_rows, d_z1_);

  // A1 = tanh(Z1)  -- готовая операция cuDNN.
  SetHiddenDescriptor(n_rows);
  const float alpha = 1.0f;
  const float beta = 0.0f;
  CUDNN_CHECK(cudnnActivationForward(handle_, act_desc_, &alpha, hidden_desc_,
                                     d_z1_, &beta, hidden_desc_, d_a1_));

  // Y = A1 . W2 + b2  (свой Map/Reduce-кернел на поток-на-строку)
  LaunchLinear2Forward(d_a1_, w2, b2, n_rows, d_y_hat);
}

void Mlp::Backward(const float* d_x, const float* d_y_hat,
                   const float* d_y_true, int n_rows) {
  // LaunchColumnWeightedSum прибавляет через atomicAdd, а не перезаписывает
  // (см. kernels.h) — поэтому весь d_grads_ обнуляем один раз здесь, перед
  // всеми четырьмя вызовами ниже.
  CUDA_CHECK(cudaMemset(d_grads_, 0, kNumParams * sizeof(float)));

  // dOut = dL/dY = (2/n_rows) * (y_hat - y_true)   (Map-кернел)
  LaunchOutputGrad(d_y_hat, d_y_true, n_rows, d_dout_);

  const float* w2 = d_params_ + kOffsetW2;

  // dA1 = dOut outer W2   (Map-кернел)
  LaunchHiddenGrad(d_dout_, w2, n_rows, d_da1_);

  // dZ1 = dA1 * tanh'(Z1)   -- backward готовой активации cuDNN.
  SetHiddenDescriptor(n_rows);
  const float alpha = 1.0f;
  const float beta = 0.0f;
  CUDNN_CHECK(cudnnActivationBackward(handle_, act_desc_, &alpha, hidden_desc_,
                                      d_a1_, hidden_desc_, d_da1_, hidden_desc_,
                                      d_z1_, &beta, hidden_desc_, d_dz1_));

  // dW1[h] = sum_n x[n] * dZ1[n, h]
  LaunchColumnWeightedSum(d_dz1_, n_rows, kHiddenDim, d_x,
                          d_grads_ + kOffsetW1);
  // db1[h] = sum_n dZ1[n, h]
  LaunchColumnWeightedSum(d_dz1_, n_rows, kHiddenDim, /*row_scale=*/nullptr,
                          d_grads_ + kOffsetB1);
  // dW2[h] = sum_n a1[n, h] * dOut[n]
  LaunchColumnWeightedSum(d_a1_, n_rows, kHiddenDim, d_dout_,
                          d_grads_ + kOffsetW2);
  // db2 = sum_n dOut[n]  -- тот же общий Reduce, частный случай n_cols=1.
  LaunchColumnWeightedSum(d_dout_, n_rows, /*n_cols=*/1, /*row_scale=*/nullptr,
                          d_grads_ + kOffsetB2);
}

void Mlp::SgdStep(float lr) {
  LaunchSgdUpdate(d_params_, d_grads_, kNumParams, lr);
}

float Mlp::SumSquaredError(const float* d_y_hat, const float* d_y_true,
                           int n_rows) {
  // Сумма (y_hat - y_true)^2 по батчу, через свой GPU Reduce (без деления
  // на n_rows — это делает вызывающий код в main.cu).
  CUDA_CHECK(cudaMemset(d_reduce_result_, 0, sizeof(float)));
  LaunchSquaredErrorReduce(d_y_hat, d_y_true, n_rows, d_reduce_result_);

  float result = 0.0f;
  CUDA_CHECK(cudaMemcpy(&result, d_reduce_result_, sizeof(float),
                        cudaMemcpyDeviceToHost));
  return result;
}

// Простой текстовый формат чекпоинта — специально не бинарный, чтобы его
// было легко открыть глазами и отладить, если что-то пошло не так.
// Файл занимает меньше 1 КиБ (49 чисел)
bool Mlp::SaveCheckpoint(const char* path) const {
  std::vector<float> h_params(kNumParams);
  CUDA_CHECK(cudaMemcpy(h_params.data(), d_params_, kNumParams * sizeof(float),
                        cudaMemcpyDeviceToHost));

  std::FILE* f = std::fopen(path, "w");
  if (f == nullptr) {
    return false;
  }
  std::fprintf(f, "%d %d %d\n", kInputDim, kHiddenDim, kOutputDim);
  for (int i = 0; i < kNumParams; ++i) {
    std::fprintf(f, "%.9g\n", h_params[i]);
  }
  std::fclose(f);
  return true;
}

bool Mlp::LoadCheckpoint(const char* path) {
  std::FILE* f = std::fopen(path, "r");
  if (f == nullptr) {
    return false;
  }

  int input_dim = 0;
  int hidden_dim = 0;
  int output_dim = 0;
  if (std::fscanf(f, "%d %d %d", &input_dim, &hidden_dim, &output_dim) != 3) {
    std::fclose(f);
    return false;
  }
  if (input_dim != kInputDim || hidden_dim != kHiddenDim ||
      output_dim != kOutputDim) {
    std::fclose(f);
    return false;
  }

  std::vector<float> h_params(kNumParams);
  for (int i = 0; i < kNumParams; ++i) {
    if (std::fscanf(f, "%f", &h_params[i]) != 1) {
      std::fclose(f);
      return false;
    }
  }
  std::fclose(f);

  CUDA_CHECK(cudaMemcpy(d_params_, h_params.data(), kNumParams * sizeof(float),
                        cudaMemcpyHostToDevice));
  return true;
}