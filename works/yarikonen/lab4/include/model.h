#pragma once

#include <cuda_runtime.h>
#include <cudnn.h>

#include <cstddef>
#include <stdexcept>
#include <string>

constexpr int hidden_size = 16;

inline void CudaCheck(cudaError_t result, const char *operation) {
  if (result != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(result));
  }
}

struct DeviceMemory {
  float *data = nullptr;

  DeviceMemory(std::size_t count) {
    CudaCheck(cudaMalloc(&data, count * sizeof(float)), "cudaMalloc");
  }

  ~DeviceMemory() { cudaFree(data); }
};

struct Parameters {
  DeviceMemory d_w1{hidden_size};
  DeviceMemory d_b1{hidden_size};
  DeviceMemory d_w2{hidden_size};
  DeviceMemory d_b2{1};
};

inline void CudnnCheck(cudnnStatus_t result) {
  if (result != CUDNN_STATUS_SUCCESS) {
    throw std::runtime_error(cudnnGetErrorString(result));
  }
}

struct TanhLayer {
  cudnnHandle_t handle = nullptr;
  cudnnTensorDescriptor_t tensor = nullptr;
  cudnnActivationDescriptor_t activation = nullptr;

  void Init() {
    CudnnCheck(cudnnCreate(&handle));
    CudnnCheck(cudnnCreateTensorDescriptor(&tensor));
    CudnnCheck(cudnnCreateActivationDescriptor(&activation));
    CudnnCheck(cudnnSetActivationDescriptor(activation, CUDNN_ACTIVATION_TANH,
                                            CUDNN_PROPAGATE_NAN, 0.0));
  }

  ~TanhLayer() {
    if (activation) {
      cudnnDestroyActivationDescriptor(activation);
    }
    if (tensor) {
      cudnnDestroyTensorDescriptor(tensor);
    }
    if (handle) {
      cudnnDestroy(handle);
    }
  }
};

constexpr int reduce_threads = 256;

struct Buffers {
  DeviceMemory d_z, d_h, d_prediction, d_errors, d_grad_y, d_partial, d_grad_h,
      d_grad_z;
  Buffers(int n)
      : d_z(n * hidden_size),
        d_h(n * hidden_size),
        d_prediction(n),
        d_errors(n),
        d_grad_y(n),
        d_partial((n + reduce_threads - 1) / reduce_threads),
        d_grad_h(n * hidden_size),
        d_grad_z(n * hidden_size) {}
};
