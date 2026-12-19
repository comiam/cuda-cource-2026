#include "layer.h"

#include <algorithm>

#include "ops.h"

namespace {

constexpr float one = 1;
constexpr float zero = 0;
constexpr auto forward_algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
constexpr auto backward_data_algo = CUDNN_CONVOLUTION_BWD_DATA_ALGO_1;
constexpr auto backward_filter_algo = CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1;

void TensorShape(cudnnTensorDescriptor_t tensor, int n, int c, int side) {
  Dnn(cudnnSetTensor4dDescriptor(tensor, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, n,
                                 c, side, side));
}

}  // namespace

Layer::Layer(Spec spec, int capacity, bool training)
    : spec_(spec),
      z_(Device<float>(capacity * spec.filters * spec.side * spec.side)),
      pooled_(Device<float>(
          spec.pool ? capacity * spec.filters * spec.side * spec.side / 4 : 1)),
      pool_grad_(Device<float>(spec.pool && training ? capacity * spec.filters *
                                                           spec.side * spec.side
                                                     : 1)) {
  TensorShape(bias_desc_.get(), 1, spec.filters, 1);
  Dnn(cudnnSetFilter4dDescriptor(filter_.get(), CUDNN_DATA_FLOAT,
                                 CUDNN_TENSOR_NCHW, spec.filters, spec.channels,
                                 spec.kernel, spec.kernel));
  const int pad = spec.kernel / 2;
  Dnn(cudnnSetConvolution2dDescriptor(convolution_.get(), pad, pad, 1, 1, 1, 1,
                                      CUDNN_CROSS_CORRELATION,
                                      CUDNN_DATA_FLOAT));
  Dnn(cudnnSetConvolutionMathType(convolution_.get(), CUDNN_FMA_MATH));
  if (spec.pool) {
    Dnn(cudnnSetPooling2dDescriptor(pool_.get(),
                                    CUDNN_POOLING_MAX_DETERMINISTIC,
                                    CUDNN_PROPAGATE_NAN, 2, 2, 0, 0, 2, 2));
  }
}

void Layer::SetBatch(int batch) {
  batch_ = batch;
  TensorShape(input_desc_.get(), batch, spec_.channels, spec_.side);
  TensorShape(output_desc_.get(), batch, spec_.filters, spec_.side);
  if (spec_.pool) {
    TensorShape(pooled_desc_.get(), batch, spec_.filters, spec_.side / 2);
  }
}

std::size_t Layer::Workspace(cudnnHandle_t handle, bool training) const {
  std::size_t forward = 0;
  Dnn(cudnnGetConvolutionForwardWorkspaceSize(
      handle, input_desc_.get(), filter_.get(), convolution_.get(),
      output_desc_.get(), forward_algo, &forward));
  if (!training) {
    return forward;
  }
  std::size_t data = 0;
  std::size_t filter = 0;
  Dnn(cudnnGetConvolutionBackwardDataWorkspaceSize(
      handle, filter_.get(), output_desc_.get(), convolution_.get(),
      input_desc_.get(), backward_data_algo, &data));
  Dnn(cudnnGetConvolutionBackwardFilterWorkspaceSize(
      handle, input_desc_.get(), output_desc_.get(), convolution_.get(),
      filter_.get(), backward_filter_algo, &filter));
  return std::max({forward, data, filter});
}

const float* Layer::Forward(cudnnHandle_t handle, const float* x,
                            const float* weights, void* workspace,
                            std::size_t bytes) {
  input_ = x;
  Dnn(cudnnConvolutionForward(handle, &one, input_desc_.get(), x, filter_.get(),
                              weights, convolution_.get(), forward_algo,
                              workspace, bytes, &zero, output_desc_.get(),
                              z_.get()));
  const int spatial = spec_.side * spec_.side;
  BiasRelu(z_.get(), weights + spec_.WeightCount(),
           batch_ * spec_.filters * spatial, spec_.filters, spatial,
           spec_.relu);
  if (spec_.pool) {
    Dnn(cudnnPoolingForward(handle, pool_.get(), &one, output_desc_.get(),
                            z_.get(), &zero, pooled_desc_.get(),
                            pooled_.get()));
    return pooled_.get();
  }
  return z_.get();
}

void Layer::Backward(cudnnHandle_t handle, const float* weights,
                     float* gradient, float* dy, float* dx, void* workspace,
                     std::size_t bytes) {
  if (spec_.pool) {
    Dnn(cudnnPoolingBackward(handle, pool_.get(), &one, pooled_desc_.get(),
                             pooled_.get(), pooled_desc_.get(), dy,
                             output_desc_.get(), z_.get(), &zero,
                             output_desc_.get(), pool_grad_.get()));
    dy = pool_grad_.get();
  }
  if (spec_.relu) {
    ReluGradient(z_.get(), dy,
                 batch_ * spec_.filters * spec_.side * spec_.side);
  }
  Dnn(cudnnConvolutionBackwardFilter(handle, &one, input_desc_.get(), input_,
                                     output_desc_.get(), dy, convolution_.get(),
                                     backward_filter_algo, workspace, bytes,
                                     &zero, filter_.get(), gradient));
  Dnn(cudnnConvolutionBackwardBias(handle, &one, output_desc_.get(), dy, &zero,
                                   bias_desc_.get(),
                                   gradient + spec_.WeightCount()));
  if (dx) {
    Dnn(cudnnConvolutionBackwardData(handle, &one, filter_.get(), weights,
                                     output_desc_.get(), dy, convolution_.get(),
                                     backward_data_algo, workspace, bytes,
                                     &zero, input_desc_.get(), dx));
  }
}

int Layer::Parameters() const { return spec_.WeightCount() + spec_.filters; }
