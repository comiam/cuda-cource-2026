#ifndef CUDA_LAB5_LAYER_H_
#define CUDA_LAB5_LAYER_H_

#include "device.h"
#include "network.h"

using Tensor = decltype(MakeHandle<cudnnTensorDescriptor_t>(
    cudnnCreateTensorDescriptor, cudnnDestroyTensorDescriptor));

class Layer {
 public:
  Layer(Spec spec, int capacity, bool training);
  void SetBatch(int batch);
  std::size_t Workspace(cudnnHandle_t handle, bool training) const;
  const float* Forward(cudnnHandle_t handle, const float* x,
                       const float* weights, void* workspace,
                       std::size_t bytes);
  void Backward(cudnnHandle_t handle, const float* weights, float* gradient,
                float* dy, float* dx, void* workspace, std::size_t bytes);
  int Parameters() const;

 private:
  Spec spec_;
  int batch_ = 0;
  const float* input_ = nullptr;
  decltype(Device<float>(1)) z_, pooled_, pool_grad_;
  Tensor input_desc_ = MakeHandle<cudnnTensorDescriptor_t>(
      cudnnCreateTensorDescriptor, cudnnDestroyTensorDescriptor);
  Tensor output_desc_ = MakeHandle<cudnnTensorDescriptor_t>(
      cudnnCreateTensorDescriptor, cudnnDestroyTensorDescriptor);
  Tensor bias_desc_ = MakeHandle<cudnnTensorDescriptor_t>(
      cudnnCreateTensorDescriptor, cudnnDestroyTensorDescriptor);
  Tensor pooled_desc_ = MakeHandle<cudnnTensorDescriptor_t>(
      cudnnCreateTensorDescriptor, cudnnDestroyTensorDescriptor);
  decltype(MakeHandle<cudnnFilterDescriptor_t>(
      cudnnCreateFilterDescriptor, cudnnDestroyFilterDescriptor)) filter_ =
      MakeHandle<cudnnFilterDescriptor_t>(cudnnCreateFilterDescriptor,
                                          cudnnDestroyFilterDescriptor);
  decltype(MakeHandle<cudnnConvolutionDescriptor_t>(
      cudnnCreateConvolutionDescriptor,
      cudnnDestroyConvolutionDescriptor)) convolution_ =
      MakeHandle<cudnnConvolutionDescriptor_t>(
          cudnnCreateConvolutionDescriptor, cudnnDestroyConvolutionDescriptor);
  decltype(MakeHandle<cudnnPoolingDescriptor_t>(
      cudnnCreatePoolingDescriptor, cudnnDestroyPoolingDescriptor)) pool_ =
      MakeHandle<cudnnPoolingDescriptor_t>(cudnnCreatePoolingDescriptor,
                                           cudnnDestroyPoolingDescriptor);
};

#endif  // CUDA_LAB5_LAYER_H_
