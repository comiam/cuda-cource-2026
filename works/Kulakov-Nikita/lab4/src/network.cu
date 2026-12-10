#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

#include "cuda_check.h"
#include "network.h"
#include "reduce.h"

namespace lab4 {
namespace {

__global__ void AddHiddenBias(float *values, const float *bias, int count) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  int total = count * hidden_units;
  if (index < total) {
    values[index] += bias[index % hidden_units];
  }
}

__global__ void AddOutputBias(float *values, const float *bias, int count) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count) {
    values[index] += bias[0];
  }
}

__global__ void MakeLossGradient(const float *prediction, const float *target,
                                 float *squared_error, float *gradient,
                                 int count) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count) {
    float difference = prediction[index] - target[index];
    squared_error[index] = difference * difference;
    gradient[index] = (2.0f / count) * difference;
  }
}

__global__ void MakeHiddenGradient(const float *output_gradient,
                                   const float *output_weights,
                                   float *hidden_gradient, int count) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  int total = count * hidden_units;
  if (index < total) {
    int column = index % hidden_units;
    hidden_gradient[index] =
        output_gradient[index / hidden_units] * output_weights[column];
  }
}

__global__ void ApplySgd(float *parameters, const float *gradients,
                         float learning_rate) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < parameter_count) {
    parameters[index] -= learning_rate * gradients[index];
  }
}

__global__ void PairReduceFirst(const float *loss_values,
                                const float *gradient_values, int count,
                                int stride, float *partial) {
  __shared__ float loss_sum[reduce_block];
  __shared__ float gradient_sum[reduce_block];

  int index = blockIdx.x * blockDim.x + threadIdx.x;
  float loss_value = 0.0f;
  float gradient_value = 0.0f;
  while (index < count) {
    loss_value += loss_values[index];
    gradient_value += gradient_values[index];
    index += blockDim.x * gridDim.x;
  }

  loss_sum[threadIdx.x] = loss_value;
  gradient_sum[threadIdx.x] = gradient_value;
  __syncthreads();

  for (int step = blockDim.x / 2; step > 0; step >>= 1) {
    if (threadIdx.x < step) {
      loss_sum[threadIdx.x] += loss_sum[threadIdx.x + step];
      gradient_sum[threadIdx.x] += gradient_sum[threadIdx.x + step];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    partial[blockIdx.x] = loss_sum[0];
    partial[stride + blockIdx.x] = gradient_sum[0];
  }
}

__global__ void PairReduceLast(const float *partial, int blocks, int stride,
                               int count, float *loss, float *bias_gradient) {
  __shared__ float loss_sum[reduce_block];
  __shared__ float gradient_sum[reduce_block];

  float local_loss = 0.0f;
  float local_gradient = 0.0f;
  for (int i = threadIdx.x; i < blocks; i += blockDim.x) {
    local_loss += partial[i];
    local_gradient += partial[stride + i];
  }
  loss_sum[threadIdx.x] = local_loss;
  gradient_sum[threadIdx.x] = local_gradient;
  __syncthreads();

  for (int step = blockDim.x / 2; step > 0; step >>= 1) {
    if (threadIdx.x < step) {
      loss_sum[threadIdx.x] += loss_sum[threadIdx.x + step];
      gradient_sum[threadIdx.x] += gradient_sum[threadIdx.x + step];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    *loss = loss_sum[0] / count;
    *bias_gradient = gradient_sum[0];
  }
}

int GridSize(int count) { return (count + 255) / 256; }

}  // namespace

Network::Network(int capacity, std::uint32_t seed, bool fused_reduction)
    : capacity_(capacity),
      partial_capacity_(ReducePartialCount(capacity)),
      fused_reduction_(fused_reduction) {
  if (capacity_ <= 0) {
    throw std::invalid_argument("network capacity must be positive");
  }

  Allocate();
  CUBLAS_CHECK(cublasCreate(&blas_));
  CUDNN_CHECK(cudnnCreate(&dnn_));
  CUDNN_CHECK(cudnnCreateTensorDescriptor(&hidden_desc_));
  CUDNN_CHECK(cudnnCreateActivationDescriptor(&activation_desc_));
  CUDNN_CHECK(cudnnSetActivationDescriptor(
      activation_desc_, CUDNN_ACTIVATION_TANH, CUDNN_PROPAGATE_NAN, 0.0));

  std::vector<float> initial(parameter_count);
  std::mt19937 generator(seed);
  std::uniform_real_distribution<float> first_layer(-1.0f, 1.0f);
  std::uniform_real_distribution<float> second_layer(-0.25f, 0.25f);
  for (int i = 0; i < hidden_units; ++i) {
    initial[w1_offset + i] = first_layer(generator);
    initial[b1_offset + i] = first_layer(generator);
    initial[w2_offset + i] = second_layer(generator);
  }
  initial[b2_offset] = second_layer(generator);
  SetParameters(initial);

  std::vector<float> ones(capacity_, 1.0f);
  CUDA_CHECK(cudaMemcpy(ones_, ones.data(), capacity_ * sizeof(float),
                        cudaMemcpyHostToDevice));
}

Network::~Network() { Release(); }

void Network::Allocate() {
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&params_),
                        parameter_count * sizeof(float)));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&grads_),
                        parameter_count * sizeof(float)));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&input_),
                        capacity_ * sizeof(float)));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&target_),
                        capacity_ * sizeof(float)));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&preactivation_),
                        capacity_ * hidden_units * sizeof(float)));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&hidden_),
                        capacity_ * hidden_units * sizeof(float)));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&hidden_grad_),
                        capacity_ * hidden_units * sizeof(float)));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&preactivation_grad_),
                        capacity_ * hidden_units * sizeof(float)));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&prediction_),
                        capacity_ * sizeof(float)));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&prediction_grad_),
                        capacity_ * sizeof(float)));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&squared_error_),
                        capacity_ * sizeof(float)));
  CUDA_CHECK(
      cudaMalloc(reinterpret_cast<void **>(&ones_), capacity_ * sizeof(float)));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&partial_),
                        partial_capacity_ * sizeof(float)));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&pair_partial_),
                        2 * partial_capacity_ * sizeof(float)));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&loss_), sizeof(float)));
}

void Network::Release() {
  if (activation_desc_ != nullptr) {
    cudnnDestroyActivationDescriptor(activation_desc_);
  }
  if (hidden_desc_ != nullptr) {
    cudnnDestroyTensorDescriptor(hidden_desc_);
  }
  if (dnn_ != nullptr) {
    cudnnDestroy(dnn_);
  }
  if (blas_ != nullptr) {
    cublasDestroy(blas_);
  }

  cudaFree(loss_);
  cudaFree(pair_partial_);
  cudaFree(partial_);
  cudaFree(ones_);
  cudaFree(squared_error_);
  cudaFree(prediction_grad_);
  cudaFree(prediction_);
  cudaFree(preactivation_grad_);
  cudaFree(hidden_grad_);
  cudaFree(hidden_);
  cudaFree(preactivation_);
  cudaFree(target_);
  cudaFree(input_);
  cudaFree(grads_);
  cudaFree(params_);
}

std::vector<float> Network::Parameters() const {
  std::vector<float> values(parameter_count);
  CUDA_CHECK(cudaMemcpy(values.data(), params_, parameter_count * sizeof(float),
                        cudaMemcpyDeviceToHost));
  return values;
}

void Network::SetParameters(const std::vector<float> &values) {
  if (values.size() != parameter_count) {
    throw std::invalid_argument("checkpoint must contain 49 parameters");
  }
  for (float value : values) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument("parameter is not finite");
    }
  }
  CUDA_CHECK(cudaMemcpy(params_, values.data(), parameter_count * sizeof(float),
                        cudaMemcpyHostToDevice));
}

void Network::ForwardDevice(int count) {
  const float one = 1.0f;
  const float zero = 0.0f;

  CUBLAS_CHECK(cublasSgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, hidden_units, count,
                           1, &one, params_ + w1_offset, hidden_units, input_,
                           1, &zero, preactivation_, hidden_units));

  AddHiddenBias<<<GridSize(count * hidden_units), 256>>>(
      preactivation_, params_ + b1_offset, count);
  CUDA_CHECK(cudaGetLastError());

  CUDNN_CHECK(cudnnSetTensor4dDescriptor(hidden_desc_, CUDNN_TENSOR_NCHW,
                                         CUDNN_DATA_FLOAT, count, hidden_units,
                                         1, 1));
  CUDNN_CHECK(cudnnActivationForward(dnn_, activation_desc_, &one, hidden_desc_,
                                     preactivation_, &zero, hidden_desc_,
                                     hidden_));

  CUBLAS_CHECK(cublasSgemm(blas_, CUBLAS_OP_T, CUBLAS_OP_N, 1, count,
                           hidden_units, &one, params_ + w2_offset,
                           hidden_units, hidden_, hidden_units, &zero,
                           prediction_, 1));

  // Pass the device address; dereference the bias only inside the kernel.
  AddOutputBias<<<GridSize(count), 256>>>(prediction_, params_ + b2_offset,
                                          count);
  CUDA_CHECK(cudaGetLastError());
}

void Network::BackwardDevice(int count) {
  const float one = 1.0f;
  const float zero = 0.0f;

  CUBLAS_CHECK(cublasSgemv(blas_, CUBLAS_OP_N, hidden_units, count, &one,
                           hidden_, hidden_units, prediction_grad_, 1, &zero,
                           grads_ + w2_offset, 1));

  MakeHiddenGradient<<<GridSize(count * hidden_units), 256>>>(
      prediction_grad_, params_ + w2_offset, hidden_grad_, count);
  CUDA_CHECK(cudaGetLastError());

  CUDNN_CHECK(cudnnActivationBackward(
      dnn_, activation_desc_, &one, hidden_desc_, hidden_, hidden_desc_,
      hidden_grad_, hidden_desc_, preactivation_, &zero, hidden_desc_,
      preactivation_grad_));

  CUBLAS_CHECK(cublasSgemv(blas_, CUBLAS_OP_N, hidden_units, count, &one,
                           preactivation_grad_, hidden_units, input_, 1, &zero,
                           grads_ + w1_offset, 1));
  CUBLAS_CHECK(cublasSgemv(blas_, CUBLAS_OP_N, hidden_units, count, &one,
                           preactivation_grad_, hidden_units, ones_, 1, &zero,
                           grads_ + b1_offset, 1));
}

void Network::RunBatch(const std::vector<float> &input,
                       const std::vector<float> &target, bool update,
                       float learning_rate, BatchResult *result) {
  if (input.empty() || input.size() != target.size() ||
      input.size() > static_cast<std::size_t>(capacity_)) {
    throw std::invalid_argument("invalid batch size");
  }
  int count = static_cast<int>(input.size());
  CUDA_CHECK(cudaMemcpy(input_, input.data(), count * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(target_, target.data(), count * sizeof(float),
                        cudaMemcpyHostToDevice));

  ForwardDevice(count);
  MakeLossGradient<<<GridSize(count), 256>>>(
      prediction_, target_, squared_error_, prediction_grad_, count);
  CUDA_CHECK(cudaGetLastError());

  if (fused_reduction_) {
    int blocks = ReducePartialCount(count);
    PairReduceFirst<<<blocks, reduce_block>>>(squared_error_, prediction_grad_,
                                              count, partial_capacity_,
                                              pair_partial_);
    CUDA_CHECK(cudaGetLastError());
    PairReduceLast<<<1, reduce_block>>>(pair_partial_, blocks,
                                        partial_capacity_, count, loss_,
                                        grads_ + b2_offset);
    CUDA_CHECK(cudaGetLastError());
  } else {
    ReduceSum(squared_error_, count, 1.0f / count, partial_, loss_);
    ReduceSum(prediction_grad_, count, 1.0f, partial_, grads_ + b2_offset);
  }

  BackwardDevice(count);
  if (update) {
    ApplySgd<<<1, 256>>>(params_, grads_, learning_rate);
    CUDA_CHECK(cudaGetLastError());
  }

  if (result != nullptr) {
    CUDA_CHECK(cudaMemcpy(&result->loss, loss_, sizeof(float),
                          cudaMemcpyDeviceToHost));
    result->hidden.resize(count * hidden_units);
    result->prediction.resize(count);
    result->gradient.resize(parameter_count);
    CUDA_CHECK(cudaMemcpy(result->hidden.data(), hidden_,
                          count * hidden_units * sizeof(float),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(result->prediction.data(), prediction_,
                          count * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(result->gradient.data(), grads_,
                          parameter_count * sizeof(float),
                          cudaMemcpyDeviceToHost));
  }
}

BatchResult Network::InspectBatch(const std::vector<float> &input,
                                  const std::vector<float> &target) {
  BatchResult result;
  RunBatch(input, target, false, 0.0f, &result);
  return result;
}

void Network::TrainBatch(const std::vector<float> &input,
                         const std::vector<float> &target,
                         float learning_rate) {
  RunBatch(input, target, true, learning_rate, nullptr);
}

std::vector<float> Network::Predict(const std::vector<float> &input) {
  std::vector<float> output(input.size());
  std::size_t offset = 0;
  while (offset < input.size()) {
    int count = static_cast<int>(
        std::min(static_cast<std::size_t>(capacity_), input.size() - offset));
    CUDA_CHECK(cudaMemcpy(input_, input.data() + offset, count * sizeof(float),
                          cudaMemcpyHostToDevice));
    ForwardDevice(count);
    CUDA_CHECK(cudaMemcpy(output.data() + offset, prediction_,
                          count * sizeof(float), cudaMemcpyDeviceToHost));
    offset += count;
  }
  return output;
}

float Network::EvaluateLoss(const std::vector<float> &input,
                            const std::vector<float> &target) {
  if (input.empty() || input.size() != target.size()) {
    throw std::invalid_argument("invalid data for loss calculation");
  }
  std::vector<float> prediction = Predict(input);
  double sum = 0.0;
  for (std::size_t i = 0; i < prediction.size(); ++i) {
    double difference = static_cast<double>(prediction[i]) - target[i];
    sum += difference * difference;
  }
  return static_cast<float>(sum / prediction.size());
}

}  // namespace lab4
