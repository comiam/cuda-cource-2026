#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "kernels.h"
#include "mlp.h"

void Mlp::AllocateBuffers() {
  CUDA_CHECK(cudaMalloc(&d_params_, num_params * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_grads_, num_params * sizeof(float)));

  CUDA_CHECK(cudaMalloc(&d_z1_, max_batch_ * hidden_dim * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_a1_, max_batch_ * hidden_dim * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_dout_, max_batch_ * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_da1_, max_batch_ * hidden_dim * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_dz1_, max_batch_ * hidden_dim * sizeof(float)));

  CUDA_CHECK(cudaMalloc(&d_reduce_result_, sizeof(float)));
}

void Mlp::InitCudnn() {
  CUDNN_CHECK(cudnnCreate(&handle_));
  CUDNN_CHECK(cudnnCreateTensorDescriptor(&hidden_desc_));
  CUDNN_CHECK(cudnnCreateActivationDescriptor(&act_desc_));
  CUDNN_CHECK(cudnnSetActivationDescriptor(
      act_desc_, CUDNN_ACTIVATION_TANH,
      CUDNN_NOT_PROPAGATE_NAN,  // технический флаг поведения при NaN на входе,
                                // обязательно передавать
      /*coef=*/0.0));
}

Mlp::Mlp(int max_batch) : max_batch_(max_batch) {
  AllocateBuffers();
  InitCudnn();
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
  // NCHW с N = n_rows, C = hidden_dim, H = W = 1: обычный 2D-тензор
  // "батч x признаки", представленный как cuDNN-тензор.
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(hidden_desc_, CUDNN_TENSOR_NCHW,
                                         CUDNN_DATA_FLOAT, n_rows, hidden_dim,
                                         1, 1));
}

void Mlp::InitRandom(unsigned seed) {
  // Инициализация, seed делает запуск воспроизводимым.
  std::mt19937 rng(seed);

  std::vector<float> h_params(num_params, 0.0f);

  float limit1 = 1.0f / std::sqrt(static_cast<float>(input_dim));
  std::uniform_real_distribution<float> dist1(-limit1, limit1);
  for (int h = 0; h < hidden_dim; ++h) {
    h_params[offset_w1 + h] = dist1(rng);
    h_params[offset_b1 + h] = 0.0f;
  }

  float limit2 = 1.0f / std::sqrt(static_cast<float>(hidden_dim));
  std::uniform_real_distribution<float> dist2(-limit2, limit2);
  for (int h = 0; h < hidden_dim; ++h) {
    h_params[offset_w2 + h] = dist2(rng);
  }
  h_params[offset_b2] = 0.0f;

  CUDA_CHECK(cudaMemcpy(d_params_, h_params.data(), num_params * sizeof(float),
                        cudaMemcpyHostToDevice));
}

void Mlp::Forward(const float* d_x, int n_rows, float* d_y_hat) {
  const float* w1 = d_params_ + offset_w1;
  const float* b1 = d_params_ + offset_b1;
  const float* w2 = d_params_ + offset_w2;
  const float* b2 = d_params_ + offset_b2;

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
  CUDA_CHECK(cudaMemset(d_grads_, 0, num_params * sizeof(float)));

  // dOut = dL/dY = (2/n_rows) * (y_hat - y_true)   (Map-кернел)
  LaunchOutputGrad(d_y_hat, d_y_true, n_rows, d_dout_);

  const float* w2 = d_params_ + offset_w2;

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
  LaunchColumnWeightedSum(d_dz1_, n_rows, hidden_dim, d_x,
                          d_grads_ + offset_w1);
  // db1[h] = sum_n dZ1[n, h]
  LaunchColumnWeightedSum(d_dz1_, n_rows, hidden_dim, /*row_scale=*/nullptr,
                          d_grads_ + offset_b1);
  // dW2[h] = sum_n a1[n, h] * dOut[n]
  LaunchColumnWeightedSum(d_a1_, n_rows, hidden_dim, d_dout_,
                          d_grads_ + offset_w2);
  // db2 = sum_n dOut[n]  -- тот же общий Reduce, частный случай n_cols=1.
  LaunchColumnWeightedSum(d_dout_, n_rows, /*n_cols=*/1, /*row_scale=*/nullptr,
                          d_grads_ + offset_b2);
}

void Mlp::SgdStep(float lr) {
  LaunchSgdUpdate(d_params_, d_grads_, num_params, lr);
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
  std::vector<float> h_params(num_params);
  CUDA_CHECK(cudaMemcpy(h_params.data(), d_params_, num_params * sizeof(float),
                        cudaMemcpyDeviceToHost));

  std::FILE* f = std::fopen(path, "w");
  if (f == nullptr) {
    return false;
  }
  std::fprintf(f, "%d %d %d\n", input_dim, hidden_dim, output_dim);
  for (int i = 0; i < num_params; ++i) {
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

  int file_input_dim = 0;
  int file_hidden_dim = 0;
  int file_output_dim = 0;
  if (std::fscanf(f, "%d %d %d", &file_input_dim, &file_hidden_dim,
                  &file_output_dim) != 3) {
    std::fclose(f);
    return false;
  }
  if (file_input_dim != input_dim || file_hidden_dim != hidden_dim ||
      file_output_dim != output_dim) {
    std::fclose(f);
    return false;
  }

  std::vector<float> h_params(num_params);
  for (int i = 0; i < num_params; ++i) {
    if (std::fscanf(f, "%f", &h_params[i]) != 1) {
      std::fclose(f);
      return false;
    }
  }
  std::fclose(f);

  CUDA_CHECK(cudaMemcpy(d_params_, h_params.data(), num_params * sizeof(float),
                        cudaMemcpyHostToDevice));
  return true;
}