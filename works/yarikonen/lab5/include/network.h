#pragma once
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <stdexcept>
#include <vector>

constexpr int features = 128;
constexpr int classes = 100;
constexpr int pixels = 3072;
constexpr int flat = 48 * 4 * 4;

inline void Check(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
}
inline void Check(cudnnStatus_t status) {
  if (status != CUDNN_STATUS_SUCCESS) {
    throw std::runtime_error(cudnnGetErrorString(status));
  }
}
inline void Check(cublasStatus_t status) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("cuBLAS error");
  }
}

struct Buffer {
  float *data = nullptr;
  void Init(int size) { Check(cudaMalloc(&data, size * sizeof(float))); }
  ~Buffer() { cudaFree(data); }
};

struct Conv {
  int channels, filters, side, pool, offset;
  cudnnTensorDescriptor_t input = nullptr, output = nullptr;
  cudnnFilterDescriptor_t kernel = nullptr;
  cudnnConvolutionDescriptor_t conv = nullptr;
  Buffer d_out, d_grad, d_arg;
  void Init(int in, int out, int size, int stride, int capacity, int &count);
  void SetBatch(int n);
  ~Conv();
};

struct Net {
  cudnnHandle_t dnn = nullptr;
  cublasHandle_t blas = nullptr;
  Conv layers[5];
  int fc1, gamma, beta, fc2, fc3, bias, count = 0;
  Buffer d_weights, d_grads, d_first, d_second;
  Buffer d_x, d_y, d_temp, d_hidden, d_fc, d_logits, d_loss, d_pred;
  Buffer d_norm, d_inv, d_grad_logits, d_grad_fc, d_grad_hidden, d_grad_linear;
  void Init(int capacity, int seed);
  void Reset(int seed);
  void Forward(int n);
  void Loss(int n);
  void Backward(int n);
  void Update(int step, float lr);
  void LinearBackward(int n);
  ~Net();
};
