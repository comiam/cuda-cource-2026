#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "utils.h"

constexpr int NORM_FEATURES = 512;

// Смещения в элементах FP32 одинаковы для весов и их градиентов.
struct ParameterSlice {
  int weight_offset = 0;
  int bias_offset = 0;
};

struct ConvLayer {
  int input_channels;
  int output_channels;
  int spatial;
  int kernel_size;
  bool pooled;
  ParameterSlice parameters{};

  cudnnTensorDescriptor_t input = nullptr;
  cudnnTensorDescriptor_t activation = nullptr;
  cudnnTensorDescriptor_t output = nullptr;
  cudnnTensorDescriptor_t bias = nullptr;
  cudnnFilterDescriptor_t filter = nullptr;
  cudnnConvolutionDescriptor_t convolution = nullptr;

  float* d_activation = nullptr;
  float* d_output = nullptr;
  float* d_output_gradient = nullptr;
  float* d_activation_gradient = nullptr;
};

struct LinearLayer {
  int input_size;
  int output_size;
  ParameterSlice parameters{};
  cudnnTensorDescriptor_t output = nullptr;
  cudnnTensorDescriptor_t bias = nullptr;
  float* d_output = nullptr;
  float* d_output_gradient = nullptr;
};

struct Cnn {
  std::array<ConvLayer, 5> convolutions{{
      {3, 64, 32, 3, true},
      {64, 192, 16, 5, true},
      {192, 384, 8, 3, false},
      {384, 256, 8, 3, false},
      {256, 256, 8, 3, true},
  }};
  LinearLayer hidden{256 * 4 * 4, NORM_FEATURES};
  LinearLayer classifier_hidden{NORM_FEATURES, 256};
  LinearLayer classifier_output{256, CLASS_COUNT};
  ParameterSlice norm{};
  int parameter_count = 0;

  cudaStream_t stream = nullptr;
  cublasHandle_t cublas = nullptr;
  cudnnHandle_t cudnn = nullptr;
  cudnnPoolingDescriptor_t pooling = nullptr;
  int descriptor_batch_size = 0;
  std::array<bool, MAX_BATCH_SIZE + 1> workspace_checked{};

  float* d_parameters = nullptr;
  float* d_gradients = nullptr;
  float* d_normalized = nullptr;
  float* d_inverse_stddev = nullptr;
  float* d_norm_output = nullptr;
  float* d_norm_gradient = nullptr;
  float* d_ones = nullptr;
  void* d_workspace = nullptr;
  std::size_t workspace_bytes = 0;
  std::size_t gpu_bytes = 0;

  const float* Forward(const float* d_inputs, int batch_size, int block_size);
  void Backward(const float* d_inputs, int batch_size, int block_size,
                bool accumulate = false) const;
};

Cnn MakeModel();
std::vector<float> InitializeParameters(const Cnn& model, std::uint32_t seed);
void PrepareModel(Cnn& model, const std::vector<float>& h_parameters,
                  int batch_capacity, bool training);
void ReleaseModel(Cnn& model);
std::vector<float> DownloadParameters(const Cnn& model);
void SgdStep(const Cnn& model, float learning_rate, int block_size);

// Размеры тензоров и рабочая память cuDNN зависят от текущей части батча.
int ConvOutputSpatial(const ConvLayer& layer);
void PrepareLayerDescriptors(Cnn& model);
void ReleaseLayerDescriptors(Cnn& model);
void SetModelBatch(Cnn& model, int batch_size);

void LaunchReluForward(float* d_values, int n, int block_size,
                       cudaStream_t stream);
void LaunchReluBackward(const float* d_values, float* d_gradients, int n,
                        int block_size, cudaStream_t stream);

void ConvForward(const Cnn& model, const ConvLayer& layer,
                 const float* d_inputs, int batch_size, int block_size);
void ConvBackward(const Cnn& model, const ConvLayer& layer,
                  const float* d_inputs, float* d_input_gradient,
                  int batch_size, int block_size, float beta);
void LinearForward(const Cnn& model, const LinearLayer& layer,
                   const float* d_inputs, int batch_size);
void LinearBackward(const Cnn& model, const LinearLayer& layer,
                    const float* d_inputs, float* d_input_gradient,
                    int batch_size, float beta);
