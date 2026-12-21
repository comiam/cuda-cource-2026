#include <algorithm>
#include <cmath>

#include "ops.h"

namespace lab5 {
namespace {
constexpr int threads = 128;
constexpr float epsilon = 1e-5f;
__device__ float Sum(float v, float* shared) {
  int t = threadIdx.x;
  shared[t] = v;
  __syncthreads();
  for (int stride = threads / 2; stride > 0; stride /= 2) {
    if (t < stride) shared[t] += shared[t + stride];
    __syncthreads();
  }
  float result = shared[0];
  __syncthreads();
  return result;
}
__global__ void AffineKernel(float* x, const float* b, int count, int c,
                             int spatial, bool relu) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    float v = x[i] + b[(i / spatial) % c];
    x[i] = relu ? fmaxf(0.0f, v) : v;
  }
}
__global__ void ReluKernel(float* x, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) x[i] = fmaxf(0.0f, x[i]);
}
__global__ void ReluGradKernel(float* g, const float* y, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count && y[i] <= 0.0f) g[i] = 0.0f;
}
__global__ void BiasKernel(const float* g, float* db, int n, int c, int s) {
  __shared__ float shared[threads];
  int channel = blockIdx.x;
  float v = 0;
  for (int i = threadIdx.x; i < n * s; i += threads) {
    v += g[(i / s * c + channel) * s + i % s];
  }
  v = Sum(v, shared);
  if (threadIdx.x == 0) db[channel] = v;
}
__global__ void UpdateKernel(float* p, const float* g, float* v, int count,
                             float lr) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    v[i] = 0.9f * v[i] + g[i];
    p[i] -= lr * v[i];
  }
}
__global__ void NormKernel(const float* x, const float* gamma,
                           const float* beta, float* y, float* mean, float* inv,
                           int d) {
  __shared__ float shared[threads];
  int row = blockIdx.x;
  x += row * d;
  y += row * d;
  float v = 0;
  for (int j = threadIdx.x; j < d; j += threads) v += x[j];
  float m = Sum(v, shared) / d;
  v = 0;
  for (int j = threadIdx.x; j < d; j += threads) {
    float centered = x[j] - m;
    v += centered * centered;
  }
  float r = rsqrtf(Sum(v, shared) / d + epsilon);
  if (threadIdx.x == 0) {
    mean[row] = m;
    inv[row] = r;
  }
  for (int j = threadIdx.x; j < d; j += threads) {
    y[j] = (x[j] - m) * r * gamma[j] + beta[j];
  }
}
__global__ void NormInputGrad(const float* x, const float* gamma,
                              const float* mean, const float* inv,
                              const float* dy, float* dx, int d) {
  __shared__ float shared[threads];
  int row = blockIdx.x;
  x += row * d;
  dy += row * d;
  dx += row * d;
  float m = mean[row], r = inv[row], a = 0, b = 0;
  for (int j = threadIdx.x; j < d; j += threads) {
    float u = dy[j] * gamma[j];
    a += u;
    b += u * (x[j] - m) * r;
  }
  a = Sum(a, shared) / d;
  b = Sum(b, shared) / d;
  for (int j = threadIdx.x; j < d; j += threads) {
    dx[j] = r * (dy[j] * gamma[j] - a - (x[j] - m) * r * b);
  }
}
__global__ void NormParamGrad(const float* x, const float* mean,
                              const float* inv, const float* dy, float* dg,
                              float* db, int n, int d) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= d) return;
  float a = 0, b = 0;
  for (int i = 0; i < n; ++i) {
    float u = dy[i * d + j];
    a += u * (x[i * d + j] - mean[i]) * inv[i];
    b += u;
  }
  dg[j] = a;
  db[j] = b;
}
__global__ void LossKernel(const float* logits, const int* labels, float* prob,
                           float* loss, float* grad, int* pred, int n) {
  __shared__ float shared[threads];
  int i = blockIdx.x, j = threadIdx.x;
  float z = j < 100 ? logits[i * 100 + j] : -INFINITY;
  shared[j] = z;
  __syncthreads();
  for (int stride = threads / 2; stride > 0; stride /= 2) {
    if (j < stride) shared[j] = fmaxf(shared[j], shared[j + stride]);
    __syncthreads();
  }
  float m = shared[0];
  __syncthreads();
  float e = expf(z - m);
  float total = Sum(e, shared);
  if (j < 100) {
    float p = e / total;
    prob[i * 100 + j] = p;
    grad[i * 100 + j] = (p - (j == labels[i] ? 1.0f : 0.0f)) / n;
  }
  if (j == 0) {
    loss[i] = (m - logits[i * 100 + labels[i]]) + logf(total);
    int best = 0;
    for (int k = 1; k < 100; ++k) {
      if (logits[i * 100 + k] > logits[i * 100 + best]) best = k;
    }
    pred[i] = best;
  }
}
// Two-buffer logical Hillis-Steele scan: barriers protect reads before writes.
__global__ void ScanBlocks(const int* x, int* y, int* sums, int n) {
  __shared__ int shared[threads];
  int t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
  int v = i < n ? x[i] : 0;
  shared[t] = v;
  __syncthreads();
  for (int stride = 1; stride < threads; stride *= 2) {
    int add = t >= stride ? shared[t - stride] : 0;
    __syncthreads();
    shared[t] += add;
    __syncthreads();
  }
  if (i < n) y[i] = shared[t] - v;
  if (t == threads - 1) sums[blockIdx.x] = shared[t];
}
__global__ void AddOffsets(int* y, const int* offsets, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] += offsets[blockIdx.x];
}
__global__ void Scatter(const int* mask, const int* offsets, int* indices,
                        int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && mask[i]) indices[offsets[i]] = i;
}
void Scan(const int* x, int* y, int n) {
  int blocks = Blocks(n);
  Buffer<int> sums(blocks);
  ScanBlocks<<<blocks, threads>>>(x, y, sums.data(), n);
  CheckLaunch();
  if (blocks > 1) {
    Buffer<int> offsets(blocks);
    Scan(sums.data(), offsets.data(), blocks);
    AddOffsets<<<blocks, threads>>>(y, offsets.data(), n);
    CheckLaunch();
  }
}
}  // namespace
void Affine(float* values, const float* bias, int n, int c, int spatial,
            bool relu, bool fused) {
  int count = n * c * spatial;
  AffineKernel<<<Blocks(count), threads>>>(values, bias, count, c, spatial,
                                           relu && fused);
  if (relu && !fused) ReluKernel<<<Blocks(count), threads>>>(values, count);
  CheckLaunch();
}
void Relu(float* values, int count) {
  ReluKernel<<<Blocks(count), threads>>>(values, count);
  CheckLaunch();
}
void ReluBackward(float* grad, const float* output, int count) {
  ReluGradKernel<<<Blocks(count), threads>>>(grad, output, count);
  CheckLaunch();
}
void BiasGradient(const float* grad, float* bias_grad, int n, int c,
                  int spatial) {
  BiasKernel<<<c, threads>>>(grad, bias_grad, n, c, spatial);
  CheckLaunch();
}
void Update(float* values, const float* grad, float* velocity, int count,
            float lr) {
  UpdateKernel<<<Blocks(count), threads>>>(values, grad, velocity, count, lr);
  CheckLaunch();
}
void LayerNorm(const float* x, const float* gamma, const float* beta, float* y,
               float* mean, float* inv, int n, int d) {
  NormKernel<<<n, threads>>>(x, gamma, beta, y, mean, inv, d);
  CheckLaunch();
}
void LayerNormBackward(const float* x, const float* gamma, const float* mean,
                       const float* inv, const float* dy, float* dx, float* dg,
                       float* db, int n, int d) {
  NormInputGrad<<<n, threads>>>(x, gamma, mean, inv, dy, dx, d);
  NormParamGrad<<<Blocks(d), threads>>>(x, mean, inv, dy, dg, db, n, d);
  CheckLaunch();
}
void CrossEntropy(const float* logits, const int* labels, float* prob,
                  float* loss, float* grad, int* prediction, int n) {
  LossKernel<<<n, threads>>>(logits, labels, prob, loss, grad, prediction, n);
  CheckLaunch();
}
std::vector<int> CompactErrors(const std::vector<int>& mask) {
  int n = static_cast<int>(mask.size());
  if (!n) return {};
  Buffer<int> input(n), offsets(n);
  input.Upload(mask.data(), n);
  Scan(input.data(), offsets.data(), n);
  int count = 0;
  CheckCuda(cudaMemcpy(&count, offsets.data() + n - 1, sizeof(int),
                       cudaMemcpyDeviceToHost));
  count += mask.back();
  if (!count) return {};
  Buffer<int> indices(count);
  Scatter<<<Blocks(n), threads>>>(input.data(), offsets.data(), indices.data(),
                                  n);
  CheckLaunch();
  return indices.Host();
}
}  // namespace lab5
