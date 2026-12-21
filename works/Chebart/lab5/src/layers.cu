#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <algorithm>
#include <cstddef>

#include "kernels.h"
#include "model.h"
#include "utils.h"

namespace {

constexpr float ONE = 1.0f;
constexpr float ZERO = 0.0f;
constexpr auto CONV_FORWARD = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
constexpr auto CONV_FILTER_BACKWARD = CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1;
constexpr auto CONV_DATA_BACKWARD = CUDNN_CONVOLUTION_BWD_DATA_ALGO_1;

int ActivationSize(const ConvLayer& layer, int batch_size) {
  return batch_size * layer.output_channels * layer.spatial * layer.spatial;
}

void AddBias(const Cnn& model, const ParameterSlice& parameters,
             cudnnTensorDescriptor_t bias, cudnnTensorDescriptor_t tensor,
             float* d_output) {
  CheckCudnn(cudnnAddTensor(model.cudnn, &ONE, bias,
                            model.d_parameters + parameters.bias_offset, &ONE,
                            tensor, d_output),
             "add bias");
}

void SetTensor(cudnnTensorDescriptor_t tensor, int batch_size, int channels,
               int spatial) {
  CheckCudnn(
      cudnnSetTensor4dDescriptor(tensor, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
                                 batch_size, channels, spatial, spatial),
      "set tensor dimensions");
}

void SetConvBatch(const ConvLayer& layer, int batch_size) {
  SetTensor(layer.input, batch_size, layer.input_channels, layer.spatial);
  SetTensor(layer.activation, batch_size, layer.output_channels, layer.spatial);
  SetTensor(layer.output, batch_size, layer.output_channels,
            ConvOutputSpatial(layer));
}

std::size_t ConvWorkspaceBytes(const Cnn& model, const ConvLayer& layer) {
  std::size_t forward_bytes = 0;
  CheckCudnn(cudnnGetConvolutionForwardWorkspaceSize(
                 model.cudnn, layer.input, layer.filter, layer.convolution,
                 layer.activation, CONV_FORWARD, &forward_bytes),
             "query convolution forward workspace");

  if (model.d_gradients == nullptr) {
    return forward_bytes;
  }

  std::size_t filter_bytes = 0;
  std::size_t data_bytes = 0;
  CheckCudnn(cudnnGetConvolutionBackwardFilterWorkspaceSize(
                 model.cudnn, layer.input, layer.activation, layer.convolution,
                 layer.filter, CONV_FILTER_BACKWARD, &filter_bytes),
             "query convolution filter workspace");
  CheckCudnn(cudnnGetConvolutionBackwardDataWorkspaceSize(
                 model.cudnn, layer.filter, layer.activation, layer.convolution,
                 layer.input, CONV_DATA_BACKWARD, &data_bytes),
             "query convolution input workspace");
  return std::max({forward_bytes, filter_bytes, data_bytes});
}

void CreateTensor(cudnnTensorDescriptor_t& tensor) {
  CheckCudnn(cudnnCreateTensorDescriptor(&tensor), "create tensor descriptor");
}

void PrepareConvDescriptors(ConvLayer& layer) {
  CreateTensor(layer.input);
  CreateTensor(layer.activation);
  CreateTensor(layer.output);
  CreateTensor(layer.bias);
  SetTensor(layer.bias, 1, layer.output_channels, 1);

  CheckCudnn(cudnnCreateFilterDescriptor(&layer.filter),
             "create filter descriptor");
  CheckCudnn(cudnnSetFilter4dDescriptor(
                 layer.filter, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW,
                 layer.output_channels, layer.input_channels, layer.kernel_size,
                 layer.kernel_size),
             "set convolution filter");

  const int padding = layer.kernel_size / 2;
  CheckCudnn(cudnnCreateConvolutionDescriptor(&layer.convolution),
             "create convolution");
  CheckCudnn(cudnnSetConvolution2dDescriptor(
                 layer.convolution, padding, padding, 1, 1, 1, 1,
                 CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT),
             "set convolution");
  CheckCudnn(cudnnSetConvolutionMathType(layer.convolution, CUDNN_FMA_MATH),
             "set convolution FP32 math");
}

void EnsureWorkspace(Cnn& model, int batch_size) {
  if (model.workspace_checked[batch_size]) {
    return;
  }

  std::size_t required_bytes = model.workspace_bytes;
  for (const ConvLayer& layer : model.convolutions) {
    required_bytes = std::max(required_bytes, ConvWorkspaceBytes(model, layer));
  }

  // cuDNN может запросить другой workspace для неполного батча.
  if (required_bytes > model.workspace_bytes) {
    if (model.d_workspace != nullptr) {
      CheckCuda(cudaFree(model.d_workspace), "release old workspace");
    }
    CheckCuda(cudaMalloc(&model.d_workspace, required_bytes),
              "allocate workspace");
    model.gpu_bytes += required_bytes - model.workspace_bytes;
    model.workspace_bytes = required_bytes;
  }
  model.workspace_checked[batch_size] = true;
}

}  // namespace

int ConvOutputSpatial(const ConvLayer& layer) {
  return layer.pooled ? layer.spatial / 2 : layer.spatial;
}

void PrepareLayerDescriptors(Cnn& model) {
  for (ConvLayer& layer : model.convolutions) {
    PrepareConvDescriptors(layer);
  }

  for (LinearLayer* layer :
       {&model.hidden, &model.classifier_hidden, &model.classifier_output}) {
    CreateTensor(layer->output);
    CreateTensor(layer->bias);
    SetTensor(layer->bias, 1, layer->output_size, 1);
  }
}

void ReleaseLayerDescriptors(Cnn& model) {
  for (ConvLayer& layer : model.convolutions) {
    cudnnDestroyTensorDescriptor(layer.input);
    cudnnDestroyTensorDescriptor(layer.activation);
    cudnnDestroyTensorDescriptor(layer.output);
    cudnnDestroyTensorDescriptor(layer.bias);
    cudnnDestroyFilterDescriptor(layer.filter);
    cudnnDestroyConvolutionDescriptor(layer.convolution);
  }

  for (LinearLayer* layer :
       {&model.hidden, &model.classifier_hidden, &model.classifier_output}) {
    cudnnDestroyTensorDescriptor(layer->output);
    cudnnDestroyTensorDescriptor(layer->bias);
  }
}

void SetModelBatch(Cnn& model, int batch_size) {
  if (model.descriptor_batch_size == batch_size) {
    return;
  }
  for (const ConvLayer& layer : model.convolutions) {
    SetConvBatch(layer, batch_size);
  }

  for (const LinearLayer* layer :
       {&model.hidden, &model.classifier_hidden, &model.classifier_output}) {
    SetTensor(layer->output, batch_size, layer->output_size, 1);
  }

  EnsureWorkspace(model, batch_size);
  model.descriptor_batch_size = batch_size;
}

void LaunchReluForward(float* d_values, int n, int block_size,
                       cudaStream_t stream) {
  const int num_blocks = (n + block_size - 1) / block_size;
  ReluForward<<<num_blocks, block_size, 0, stream>>>(d_values, n);
  CheckCuda(cudaGetLastError(), "ReLU forward");
}

void LaunchReluBackward(const float* d_values, float* d_gradients, int n,
                        int block_size, cudaStream_t stream) {
  const int num_blocks = (n + block_size - 1) / block_size;
  ReluBackward<<<num_blocks, block_size, 0, stream>>>(d_values, d_gradients, n);
  CheckCuda(cudaGetLastError(), "ReLU backward");
}

void ConvForward(const Cnn& model, const ConvLayer& layer,
                 const float* d_inputs, int batch_size, int block_size) {
  CheckCudnn(
      cudnnConvolutionForward(
          model.cudnn, &ONE, layer.input, d_inputs, layer.filter,
          model.d_parameters + layer.parameters.weight_offset,
          layer.convolution, CONV_FORWARD, model.d_workspace,
          model.workspace_bytes, &ZERO, layer.activation, layer.d_activation),
      "convolution forward");
  AddBias(model, layer.parameters, layer.bias, layer.activation,
          layer.d_activation);

  const int n = ActivationSize(layer, batch_size);
  LaunchReluForward(layer.d_activation, n, block_size, model.stream);

  if (layer.pooled) {
    CheckCudnn(cudnnPoolingForward(model.cudnn, model.pooling, &ONE,
                                   layer.activation, layer.d_activation, &ZERO,
                                   layer.output, layer.d_output),
               "max pooling forward");
  }
}

void ConvBackward(const Cnn& model, const ConvLayer& layer,
                  const float* d_inputs, float* d_input_gradient,
                  int batch_size, int block_size, float beta) {
  float* d_gradient = layer.d_activation_gradient;
  if (layer.pooled) {
    CheckCudnn(cudnnPoolingBackward(model.cudnn, model.pooling, &ONE,
                                    layer.output, layer.d_output, layer.output,
                                    layer.d_output_gradient, layer.activation,
                                    layer.d_activation, &ZERO, layer.activation,
                                    d_gradient),
               "max pooling backward");
  }

  const int n = ActivationSize(layer, batch_size);
  LaunchReluBackward(layer.d_activation, d_gradient, n, block_size,
                     model.stream);

  CheckCudnn(cudnnConvolutionBackwardBias(
                 model.cudnn, &ONE, layer.activation, d_gradient, &beta,
                 layer.bias, model.d_gradients + layer.parameters.bias_offset),
             "convolution bias gradient");
  CheckCudnn(cudnnConvolutionBackwardFilter(
                 model.cudnn, &ONE, layer.input, d_inputs, layer.activation,
                 d_gradient, layer.convolution, CONV_FILTER_BACKWARD,
                 model.d_workspace, model.workspace_bytes, &beta, layer.filter,
                 model.d_gradients + layer.parameters.weight_offset),
             "convolution filter gradient");

  if (d_input_gradient != nullptr) {
    CheckCudnn(cudnnConvolutionBackwardData(
                   model.cudnn, &ONE, layer.filter,
                   model.d_parameters + layer.parameters.weight_offset,
                   layer.activation, d_gradient, layer.convolution,
                   CONV_DATA_BACKWARD, model.d_workspace, model.workspace_bytes,
                   &ZERO, layer.input, d_input_gradient),
               "convolution input gradient");
  }
}

void LinearForward(const Cnn& model, const LinearLayer& layer,
                   const float* d_inputs, int batch_size) {
  const int in = layer.input_size;
  const int out = layer.output_size;
  // cuBLAS читает пример как столбец. Строки весов [out, in] он видит
  // как столбцы [in, out], поэтому первый аргумент GEMM транспонируем.
  CheckCublas(
      cublasSgemm(model.cublas, CUBLAS_OP_T, CUBLAS_OP_N, out, batch_size, in,
                  &ONE, model.d_parameters + layer.parameters.weight_offset, in,
                  d_inputs, in, &ZERO, layer.d_output, out),
      "linear forward");
  AddBias(model, layer.parameters, layer.bias, layer.output, layer.d_output);
}

void LinearBackward(const Cnn& model, const LinearLayer& layer,
                    const float* d_inputs, float* d_input_gradient,
                    int batch_size, float beta) {
  const int in = layer.input_size;
  const int out = layer.output_size;
  const auto* d_gradient = layer.d_output_gradient;
  const float* d_weights = model.d_parameters + layer.parameters.weight_offset;
  float* d_weight_gradient = model.d_gradients + layer.parameters.weight_offset;
  float* d_bias_gradient = model.d_gradients + layer.parameters.bias_offset;

  CheckCublas(cublasSgemm(model.cublas, CUBLAS_OP_N, CUBLAS_OP_T, in, out,
                          batch_size, &ONE, d_inputs, in, d_gradient, out,
                          &beta, d_weight_gradient, in),
              "linear weight gradient");
  CheckCublas(
      cublasSgemv(model.cublas, CUBLAS_OP_N, out, batch_size, &ONE, d_gradient,
                  out, model.d_ones, 1, &beta, d_bias_gradient, 1),
      "linear bias gradient");
  CheckCublas(cublasSgemm(model.cublas, CUBLAS_OP_N, CUBLAS_OP_N, in,
                          batch_size, out, &ONE, d_weights, in, d_gradient, out,
                          &ZERO, d_input_gradient, in),
              "linear input gradient");
}
