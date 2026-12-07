/**
 * @file mlp.cu
 * @brief Perceptron layers: cuBLAS GEMMs and GEMVs, cuDNN bias and tanh, own
 * Map kernels for the loss gradient and the SGD update, own Reduce for the
 * loss.
 */

#include "kernels/mlp.h"

// Standard library and the remaining project headers.
#include <cmath>
#include <random>

#include "kernels/reduce.h"

namespace lab4 {
namespace {

constexpr int map_block = 256;

int MapGrid(int n) { return (n + map_block - 1) / map_block; }

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

// Map over the batch: grad = grad_scale * (p - y) and sq_err = (p - y)^2.
__global__ void LossGradKernel(const float* __restrict__ pred,
                               const float* __restrict__ target, int n,
                               float grad_scale, float* __restrict__ grad,
                               float* __restrict__ sq_err) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float diff = pred[i] - target[i];
    grad[i] = grad_scale * diff;
    sq_err[i] = diff * diff;
  }
}

// Map over the parameters: params -= lr * grads.
__global__ void SgdKernel(float* __restrict__ params,
                          const float* __restrict__ grads, int n, float lr) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    params[i] -= lr * grads[i];
  }
}

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------

cudnnTensorDescriptor_t CreateTensor(int n, int c) {
  cudnnTensorDescriptor_t desc = nullptr;
  CUDNN_CHECK(cudnnCreateTensorDescriptor(&desc));
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(desc, CUDNN_TENSOR_NCHW,
                                         CUDNN_DATA_FLOAT, n, c, 1, 1));
  return desc;
}

void FillUniform(std::vector<float>& values, int offset, int count, float limit,
                 std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-limit, limit);
  for (int i = 0; i < count; ++i) {
    values[offset + i] = dist(rng);
  }
}

}  // namespace

std::vector<float> InitParams(std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<float> params(param_count);
  const float limit1 = 1.0f;  // fan_in = 1
  const float limit2 = 1.0f / std::sqrt(static_cast<float>(hidden_size));
  FillUniform(params, w1_offset, hidden_size, limit1, rng);
  FillUniform(params, b1_offset, hidden_size, limit1, rng);
  FillUniform(params, w2_offset, hidden_size, limit2, rng);
  FillUniform(params, b2_offset, 1, limit2, rng);
  return params;
}

// ---------------------------------------------------------------------------
// Mlp
// ---------------------------------------------------------------------------

Mlp::Mlp(int capacity)
    : capacity_(capacity),
      params_(param_count),
      grads_(param_count),
      z_(static_cast<std::size_t>(capacity) * hidden_size),
      h_(static_cast<std::size_t>(capacity) * hidden_size),
      dh_(static_cast<std::size_t>(capacity) * hidden_size),
      dz_(static_cast<std::size_t>(capacity) * hidden_size),
      pred_(capacity),
      dpred_(capacity),
      sq_err_(capacity),
      partial_(ReducePartialCount(capacity)),
      ones_(capacity) {
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
  CUBLAS_CHECK(cublasCreate(&cublas_));
  CUBLAS_CHECK(cublasSetStream(cublas_, stream_));
  CUDNN_CHECK(cudnnCreate(&cudnn_));
  CUDNN_CHECK(cudnnSetStream(cudnn_, stream_));
  hidden_desc_ = CreateTensor(capacity, hidden_size);
  out_desc_ = CreateTensor(capacity, 1);
  b1_desc_ = CreateTensor(1, hidden_size);
  b2_desc_ = CreateTensor(1, 1);
  rows_ = capacity;
  ones_.CopyFromHost(std::vector<float>(capacity, 1.0f), stream_);
  CUDNN_CHECK(cudnnCreateActivationDescriptor(&tanh_desc_));
  CUDNN_CHECK(cudnnSetActivationDescriptor(tanh_desc_, CUDNN_ACTIVATION_TANH,
                                           CUDNN_NOT_PROPAGATE_NAN, 0.0));
}

Mlp::~Mlp() {
  cudnnDestroyActivationDescriptor(tanh_desc_);
  cudnnDestroyTensorDescriptor(b2_desc_);
  cudnnDestroyTensorDescriptor(b1_desc_);
  cudnnDestroyTensorDescriptor(out_desc_);
  cudnnDestroyTensorDescriptor(hidden_desc_);
  cudnnDestroy(cudnn_);
  cublasDestroy(cublas_);
  cudaStreamDestroy(stream_);
}

void Mlp::SetParams(const std::vector<float>& params) {
  params_.CopyFromHost(params, stream_);
}

std::vector<float> Mlp::Params() const {
  return params_.CopyToHost(param_count, stream_);
}

std::vector<float> Mlp::Grads() const {
  return grads_.CopyToHost(param_count, stream_);
}

// cuDNN descriptors carry the batch size, so a batch of another size (the
// last, incomplete one) updates them. Host-only calls, no GPU work.
void Mlp::SetRows(int n) {
  if (n == rows_) {
    return;
  }
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(
      hidden_desc_, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, n, hidden_size, 1, 1));
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(out_desc_, CUDNN_TENSOR_NCHW,
                                         CUDNN_DATA_FLOAT, n, 1, 1, 1));
  rows_ = n;
}

// Column-major C = op(A) op(B), as cuBLAS sees it.
void Mlp::Gemm(cublasOperation_t trans_a, cublasOperation_t trans_b, int m,
               int n, int k, const float* d_a, int lda, const float* d_b,
               int ldb, float* d_c, int ldc) {
  const float one = 1.0f;
  const float zero = 0.0f;
  CUBLAS_CHECK(cublasSgemm(cublas_, trans_a, trans_b, m, n, k, &one, d_a, lda,
                           d_b, ldb, &zero, d_c, ldc));
}

// d_out[i] = sum over the n columns of row i of the column-major m x n
// matrix d_a. cudnnConvolutionBackwardBias computed the same in one kernel
// whose time grew with n: 11 us at n = 32 and 290 us at n = 1000, against about
// 2 us for this GEMV.
void Mlp::RowSums(const float* d_a, int m, int n, float* d_out) {
  const float one = 1.0f;
  const float zero = 0.0f;
  CUBLAS_CHECK(cublasSgemv(cublas_, CUBLAS_OP_N, m, n, &one, d_a, m,
                           ones_.Get(), 1, &zero, d_out, 1));
}

void Mlp::Forward(const float* d_x, int n) {
  SetRows(n);
  const float one = 1.0f;
  const float zero = 0.0f;
  const float* d_params = params_.Get();
  // z (16 x n) = w1 (16 x 1) x (1 x n), then z += b1 for every row.
  Gemm(CUBLAS_OP_N, CUBLAS_OP_N, hidden_size, n, 1, d_params + w1_offset,
       hidden_size, d_x, 1, z_.Get(), hidden_size);
  CUDNN_CHECK(cudnnAddTensor(cudnn_, &one, b1_desc_, d_params + b1_offset, &one,
                             hidden_desc_, z_.Get()));
  CUDNN_CHECK(cudnnActivationForward(cudnn_, tanh_desc_, &one, hidden_desc_,
                                     z_.Get(), &zero, hidden_desc_, h_.Get()));
  // p (1 x n) = w2 (1 x 16) h (16 x n), then p += b2.
  Gemm(CUBLAS_OP_N, CUBLAS_OP_N, 1, n, hidden_size, d_params + w2_offset, 1,
       h_.Get(), hidden_size, pred_.Get(), 1);
  CUDNN_CHECK(cudnnAddTensor(cudnn_, &one, b2_desc_, d_params + b2_offset, &one,
                             out_desc_, pred_.Get()));
}

void Mlp::Loss(const float* d_y, int n, float* d_loss) {
  const float inv_n = 1.0f / static_cast<float>(n);
  LossGradKernel<<<MapGrid(n), map_block, 0, stream_>>>(
      pred_.Get(), d_y, n, 2.0f * inv_n, dpred_.Get(), sq_err_.Get());
  CUDA_CHECK(cudaGetLastError());
  ReduceSum(sq_err_.Get(), n, inv_n, partial_.Get(), d_loss, stream_);
}

void Mlp::Backward(const float* d_x, int n) {
  const float one = 1.0f;
  const float zero = 0.0f;
  const float* d_params = params_.Get();
  float* d_grads = grads_.Get();
  // dw2 (1 x 16) = dp (1 x n) h^T (n x 16), db2 = sum over rows of dp.
  Gemm(CUBLAS_OP_N, CUBLAS_OP_T, 1, hidden_size, n, dpred_.Get(), 1, h_.Get(),
       hidden_size, d_grads + w2_offset, 1);
  RowSums(dpred_.Get(), 1, n, d_grads + b2_offset);
  // dh (16 x n) = w2^T (16 x 1) dp (1 x n), dz = tanh'(z) dh.
  Gemm(CUBLAS_OP_T, CUBLAS_OP_N, hidden_size, n, 1, d_params + w2_offset, 1,
       dpred_.Get(), 1, dh_.Get(), hidden_size);
  CUDNN_CHECK(cudnnActivationBackward(
      cudnn_, tanh_desc_, &one, hidden_desc_, h_.Get(), hidden_desc_, dh_.Get(),
      hidden_desc_, z_.Get(), &zero, hidden_desc_, dz_.Get()));
  // dw1 (16 x 1) = dz (16 x n) x^T (n x 1), db1 = sum over rows of dz.
  Gemm(CUBLAS_OP_N, CUBLAS_OP_T, hidden_size, 1, n, dz_.Get(), hidden_size, d_x,
       1, d_grads + w1_offset, hidden_size);
  RowSums(dz_.Get(), hidden_size, n, d_grads + b1_offset);
}

void Mlp::Update(float lr) {
  SgdKernel<<<MapGrid(param_count), map_block, 0, stream_>>>(
      params_.Get(), grads_.Get(), param_count, lr);
  CUDA_CHECK(cudaGetLastError());
}

void Mlp::TrainStep(const float* d_x, const float* d_y, int n, float lr,
                    float* d_loss) {
  Forward(d_x, n);
  Loss(d_y, n, d_loss);
  Backward(d_x, n);
  Update(lr);
}

}  // namespace lab4
