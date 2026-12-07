/**
 * @file mlp.h
 * @brief Perceptron 1 -> 16 -> 1 with tanh, trained by mini-batch SGD on MSE.
 *
 * Forward:  z = x w1 + b1,  h = tanh(z),  p = h . w2 + b2.
 * Loss:     L = (1/n) sum_i (p_i - y_i)^2 over the n rows of the batch.
 * Backward: dp = 2 (p - y) / n,  dw2 = h^T dp,  db2 = sum dp,
 *           dh = dp w2^T,  dz = dh (1 - h^2),  dw1 = x^T dz,  db1 = sum dz.
 */

#ifndef LAB4_KERNELS_MLP_H
#define LAB4_KERNELS_MLP_H

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <cstdint>
#include <vector>

#include "utils/cuda_utils.h"

namespace lab4 {

constexpr int hidden_size = 16;

/** All parameters live in one array: w1 | b1 | w2 | b2. */
constexpr int w1_offset = 0;
constexpr int b1_offset = hidden_size;
constexpr int w2_offset = 2 * hidden_size;
constexpr int b2_offset = 3 * hidden_size;
constexpr int param_count = 3 * hidden_size + 1;

/**
 * Initial parameters as in torch.nn.Linear: every weight and bias of a layer
 * is uniform in [-1/sqrt(fan_in), 1/sqrt(fan_in)].
 */
std::vector<float> InitParams(std::uint32_t seed);

/**
 * Parameters, gradients and activation buffers for up to `capacity` rows,
 * plus the cuBLAS and cuDNN handles bound to one stream. cuBLAS does the
 * matrix products and the bias gradients (product with a vector of ones),
 * cuDNN adds the biases and runs tanh forward and backward. Rows are samples:
 * hidden activations are stored as capacity x hidden_size, row-major (a
 * column-major hidden_size x capacity matrix for cuBLAS, NCHW n x 16 x 1 x 1
 * for cuDNN).
 */
class Mlp {
 public:
  explicit Mlp(int capacity);
  ~Mlp();

  Mlp(const Mlp&) = delete;
  Mlp& operator=(const Mlp&) = delete;

  cudaStream_t Stream() const { return stream_; }
  int Capacity() const { return capacity_; }

  void SetParams(const std::vector<float>& params);
  std::vector<float> Params() const;
  std::vector<float> Grads() const;

  /** Predictions of the last Forward, n floats on the device. */
  const float* Prediction() const { return pred_.Get(); }
  /** Hidden activations h of the last Forward, n x hidden_size floats. */
  const float* Hidden() const { return h_.Get(); }

  /** p = net(x) for n <= capacity rows. */
  void Forward(const float* d_x, int n);
  /** After Forward: dp = 2 (p - y) / n and *d_loss = MSE of the batch. */
  void Loss(const float* d_y, int n, float* d_loss);
  /** After Loss: gradients of all parameters. */
  void Backward(const float* d_x, int n);
  /** params -= lr * grads, one kernel over the whole parameter array. */
  void Update(float lr);

  /** Forward, Loss, Backward and Update on one batch. */
  void TrainStep(const float* d_x, const float* d_y, int n, float lr,
                 float* d_loss);

 private:
  void SetRows(int n);
  void Gemm(cublasOperation_t trans_a, cublasOperation_t trans_b, int m, int n,
            int k, const float* d_a, int lda, const float* d_b, int ldb,
            float* d_c, int ldc);
  void RowSums(const float* d_a, int m, int n, float* d_out);

  int capacity_ = 0;
  int rows_ = 0;

  cudaStream_t stream_ = nullptr;
  cublasHandle_t cublas_ = nullptr;
  cudnnHandle_t cudnn_ = nullptr;
  cudnnTensorDescriptor_t hidden_desc_ = nullptr;  // rows x 16 x 1 x 1
  cudnnTensorDescriptor_t out_desc_ = nullptr;     // rows x 1 x 1 x 1
  cudnnTensorDescriptor_t b1_desc_ = nullptr;      // 1 x 16 x 1 x 1
  cudnnTensorDescriptor_t b2_desc_ = nullptr;      // 1 x 1 x 1 x 1
  cudnnActivationDescriptor_t tanh_desc_ = nullptr;

  DeviceFloats params_;
  DeviceFloats grads_;
  DeviceFloats z_;
  DeviceFloats h_;
  DeviceFloats dh_;
  DeviceFloats dz_;
  DeviceFloats pred_;
  DeviceFloats dpred_;
  DeviceFloats sq_err_;
  DeviceFloats partial_;
  DeviceFloats ones_;  // capacity ones for the bias gradients
};

}  // namespace lab4

#endif  // LAB4_KERNELS_MLP_H
