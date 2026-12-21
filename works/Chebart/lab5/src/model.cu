#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "kernels.h"
#include "model.h"
#include "utils.h"

namespace {

void AssignSlice(ParameterSlice& slice, int weights, int biases, int& offset) {
  slice.weight_offset = offset;
  slice.bias_offset = offset + weights;
  offset = slice.bias_offset + biases;
}

void InitializeWeights(std::vector<float>& h_parameters,
                       const ParameterSlice& slice, int fan_in,
                       std::mt19937& random) {
  const float limit = std::sqrt(6.0f / fan_in);
  std::uniform_real_distribution<float> uniform(-limit, limit);
  for (int idx = slice.weight_offset; idx < slice.bias_offset; ++idx) {
    h_parameters[idx] = uniform(random);
  }
}

void AllocateFloats(Cnn& model, float*& d_buffer, std::size_t n) {
  const std::size_t bytes = n * sizeof(float);
  CheckCuda(cudaMalloc(&d_buffer, bytes), "allocate model buffer");
  model.gpu_bytes += bytes;
}

void PrepareConv(Cnn& model, ConvLayer& layer, int batch_capacity,
                 bool training) {
  const int spatial_out = ConvOutputSpatial(layer);
  const int channels = batch_capacity * layer.output_channels;
  const int activation_count = channels * layer.spatial * layer.spatial;
  const int output_count = channels * spatial_out * spatial_out;

  AllocateFloats(model, layer.d_activation, activation_count);

  // Без pooling выход и активация используют один буфер. Освобождаем
  // отдельные выходы и их градиенты только у слоёв с pooling.
  layer.d_output = layer.d_activation;
  if (layer.pooled) {
    AllocateFloats(model, layer.d_output, output_count);
  }
  if (training) {
    AllocateFloats(model, layer.d_activation_gradient, activation_count);
    layer.d_output_gradient = layer.d_activation_gradient;
    if (layer.pooled) {
      AllocateFloats(model, layer.d_output_gradient, output_count);
    }
  }
}

void PrepareLinear(Cnn& model, LinearLayer& layer, int batch_capacity,
                   bool training) {
  const int count = batch_capacity * layer.output_size;
  AllocateFloats(model, layer.d_output, count);
  if (training) {
    AllocateFloats(model, layer.d_output_gradient, count);
  }
}

void PrepareHandles(Cnn& model) {
  CheckCuda(cudaStreamCreateWithFlags(&model.stream, cudaStreamNonBlocking),
            "create stream");
  CheckCublas(cublasCreate(&model.cublas), "create cuBLAS handle");
  CheckCublas(cublasSetStream(model.cublas, model.stream), "set cuBLAS stream");
  CheckCublas(cublasSetMathMode(model.cublas, CUBLAS_PEDANTIC_MATH),
              "set cuBLAS FP32 math");

  CheckCudnn(cudnnCreate(&model.cudnn), "create cuDNN handle");
  CheckCudnn(cudnnSetStream(model.cudnn, model.stream), "set cuDNN stream");
  CheckCudnn(cudnnCreatePoolingDescriptor(&model.pooling), "create pooling");
  CheckCudnn(cudnnSetPooling2dDescriptor(model.pooling,
                                         CUDNN_POOLING_MAX_DETERMINISTIC,
                                         CUDNN_PROPAGATE_NAN, 2, 2, 0, 0, 2, 2),
             "set pooling");
}

void ReleaseConv(ConvLayer& layer) {
  if (layer.pooled) {
    cudaFree(layer.d_output);
    cudaFree(layer.d_output_gradient);
  }
  cudaFree(layer.d_activation);
  cudaFree(layer.d_activation_gradient);
}

void ReleaseLinear(LinearLayer& layer) {
  cudaFree(layer.d_output);
  cudaFree(layer.d_output_gradient);
}

}  // namespace

Cnn MakeModel() {
  Cnn model;
  int& offset = model.parameter_count;
  for (ConvLayer& layer : model.convolutions) {
    AssignSlice(layer.parameters,
                layer.input_channels * layer.output_channels *
                    layer.kernel_size * layer.kernel_size,
                layer.output_channels, offset);
  }

  AssignSlice(model.hidden.parameters,
              model.hidden.input_size * model.hidden.output_size,
              model.hidden.output_size, offset);
  AssignSlice(model.norm, NORM_FEATURES, NORM_FEATURES, offset);
  for (LinearLayer* layer :
       {&model.classifier_hidden, &model.classifier_output}) {
    AssignSlice(layer->parameters, layer->input_size * layer->output_size,
                layer->output_size, offset);
  }
  return model;
}

std::vector<float> InitializeParameters(const Cnn& model, std::uint32_t seed) {
  std::vector<float> h_parameters(model.parameter_count, 0.0f);
  std::mt19937 random(seed);
  for (const ConvLayer& layer : model.convolutions) {
    InitializeWeights(
        h_parameters, layer.parameters,
        layer.input_channels * layer.kernel_size * layer.kernel_size, random);
  }
  for (const LinearLayer* layer :
       {&model.hidden, &model.classifier_hidden, &model.classifier_output}) {
    InitializeWeights(h_parameters, layer->parameters, layer->input_size,
                      random);
  }
  std::fill_n(h_parameters.begin() + model.norm.weight_offset, NORM_FEATURES,
              1.0f);
  return h_parameters;
}

void PrepareModel(Cnn& model, const std::vector<float>& h_parameters,
                  int batch_capacity, bool training) {
  PrepareHandles(model);
  AllocateFloats(model, model.d_parameters, model.parameter_count);
  CheckCuda(
      cudaMemcpy(model.d_parameters, h_parameters.data(),
                 h_parameters.size() * sizeof(float), cudaMemcpyHostToDevice),
      "upload parameters");
  if (training) {
    AllocateFloats(model, model.d_gradients, model.parameter_count);
    AllocateFloats(model, model.d_norm_gradient,
                   batch_capacity * NORM_FEATURES);
    AllocateFloats(model, model.d_ones, batch_capacity);
    const std::vector<float> h_ones(batch_capacity, 1.0f);
    CheckCuda(cudaMemcpy(model.d_ones, h_ones.data(),
                         h_ones.size() * sizeof(float), cudaMemcpyHostToDevice),
              "upload ones");
  }

  for (ConvLayer& layer : model.convolutions) {
    PrepareConv(model, layer, batch_capacity, training);
  }
  PrepareLinear(model, model.hidden, batch_capacity, training);
  PrepareLinear(model, model.classifier_hidden, batch_capacity, training);
  PrepareLinear(model, model.classifier_output, batch_capacity, training);

  AllocateFloats(model, model.d_normalized, batch_capacity * NORM_FEATURES);
  AllocateFloats(model, model.d_norm_output, batch_capacity * NORM_FEATURES);
  AllocateFloats(model, model.d_inverse_stddev, batch_capacity);

  PrepareLayerDescriptors(model);
  SetModelBatch(model, batch_capacity);
}

void ReleaseModel(Cnn& model) {
  for (ConvLayer& layer : model.convolutions) {
    ReleaseConv(layer);
  }
  ReleaseLinear(model.hidden);
  ReleaseLinear(model.classifier_hidden);
  ReleaseLinear(model.classifier_output);

  cudaFree(model.d_parameters);
  cudaFree(model.d_gradients);
  cudaFree(model.d_normalized);
  cudaFree(model.d_inverse_stddev);
  cudaFree(model.d_norm_output);
  cudaFree(model.d_norm_gradient);
  cudaFree(model.d_workspace);
  cudaFree(model.d_ones);

  ReleaseLayerDescriptors(model);
  cudnnDestroyPoolingDescriptor(model.pooling);
  cudnnDestroy(model.cudnn);
  cublasDestroy(model.cublas);
  cudaStreamDestroy(model.stream);
}

const float* Cnn::Forward(const float* d_inputs, int batch_size,
                          int block_size) {
  SetModelBatch(*this, batch_size);
  const float* d_features = d_inputs;
  for (const ConvLayer& layer : convolutions) {
    ConvForward(*this, layer, d_features, batch_size, block_size);
    d_features = layer.d_output;
  }

  LinearForward(*this, hidden, d_features, batch_size);

  LayerNormForward<<<batch_size, ROW_BLOCK_SIZE, 0, stream>>>(
      hidden.d_output, d_parameters + norm.weight_offset,
      d_parameters + norm.bias_offset, d_normalized, d_inverse_stddev,
      d_norm_output, NORM_FEATURES);
  CheckCuda(cudaGetLastError(), "LayerNorm forward");
  LaunchReluForward(d_norm_output, batch_size * NORM_FEATURES, block_size,
                    stream);

  LinearForward(*this, classifier_hidden, d_norm_output, batch_size);
  LaunchReluForward(classifier_hidden.d_output,
                    batch_size * classifier_hidden.output_size, block_size,
                    stream);

  LinearForward(*this, classifier_output, classifier_hidden.d_output,
                batch_size);
  return classifier_output.d_output;
}

void Cnn::Backward(const float* d_inputs, int batch_size, int block_size,
                   bool accumulate) const {
  // Между частями батча сохраняются только градиенты параметров.
  const float beta = accumulate ? 1.0f : 0.0f;
  LinearBackward(*this, classifier_output, classifier_hidden.d_output,
                 classifier_hidden.d_output_gradient, batch_size, beta);
  LaunchReluBackward(
      classifier_hidden.d_output, classifier_hidden.d_output_gradient,
      batch_size * classifier_hidden.output_size, block_size, stream);

  LinearBackward(*this, classifier_hidden, d_norm_output, d_norm_gradient,
                 batch_size, beta);
  LaunchReluBackward(d_norm_output, d_norm_gradient, batch_size * NORM_FEATURES,
                     block_size, stream);

  LayerNormBackward<<<batch_size, ROW_BLOCK_SIZE, 0, stream>>>(
      d_norm_gradient, d_normalized, d_inverse_stddev,
      d_parameters + norm.weight_offset, hidden.d_output_gradient,
      NORM_FEATURES);
  CheckCuda(cudaGetLastError(), "LayerNorm input gradients");

  LayerNormParameterGradients<<<(NORM_FEATURES + block_size - 1) / block_size,
                                block_size, 0, stream>>>(
      d_norm_gradient, d_normalized, d_gradients + norm.weight_offset,
      d_gradients + norm.bias_offset, batch_size, NORM_FEATURES, accumulate);
  CheckCuda(cudaGetLastError(), "LayerNorm parameter gradients");

  LinearBackward(*this, hidden, convolutions.back().d_output,
                 convolutions.back().d_output_gradient, batch_size, beta);

  for (int idx = static_cast<int>(convolutions.size()) - 1; idx > 0; --idx) {
    const ConvLayer& previous = convolutions[idx - 1];
    ConvBackward(*this, convolutions[idx], previous.d_output,
                 previous.d_output_gradient, batch_size, block_size, beta);
  }
  ConvBackward(*this, convolutions.front(), d_inputs, nullptr, batch_size,
               block_size, beta);
}

std::vector<float> DownloadParameters(const Cnn& model) {
  std::vector<float> h_parameters(model.parameter_count);
  CheckCuda(cudaStreamSynchronize(model.stream), "wait for parameters");
  CheckCuda(
      cudaMemcpy(h_parameters.data(), model.d_parameters,
                 h_parameters.size() * sizeof(float), cudaMemcpyDeviceToHost),
      "download parameters");
  return h_parameters;
}

void SgdStep(const Cnn& model, float learning_rate, int block_size) {
  const int n = model.parameter_count;
  SgdUpdate<<<(n + block_size - 1) / block_size, block_size, 0, model.stream>>>(
      model.d_parameters, model.d_gradients, n, learning_rate);
  CheckCuda(cudaGetLastError(), "SGD step");
}
