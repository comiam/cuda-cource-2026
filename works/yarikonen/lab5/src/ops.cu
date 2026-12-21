#include <math_constants.h>

#include "network.h"
#include "ops.h"

namespace {

__device__ float Sum(float value) {
  __shared__ float part[4];
  int j = threadIdx.x;
  for (int step = 16; step; step /= 2) {
    value += __shfl_down_sync(0xffffffff, value, step);
  }
  if (j % 32 == 0) {
    part[j / 32] = value;
  }
  __syncthreads();
  float total = part[0] + part[1] + part[2] + part[3];
  __syncthreads();
  return total;
}

__global__ void LayerNorm(const float *x, const float *gamma, const float *beta,
                          float *norm, float *inv, float *out) {
  int i = blockIdx.x;
  int j = threadIdx.x;
  int k = i * features + j;
  float diff = x[k] - Sum(x[k]) / features;
  float scale = rsqrtf(Sum(diff * diff) / features + 1e-5f);
  if (j == 0) {
    inv[i] = scale;
  }
  norm[k] = diff * scale;
  out[k] = fmaxf(0.0f, gamma[j] * norm[k] + beta[j]);
}

__global__ void InputGrad(const float *grad, const float *norm,
                          const float *inv, const float *gamma, float *dx) {
  int k = blockIdx.x * features + threadIdx.x;
  float g = grad[k] * gamma[threadIdx.x];
  float mean = Sum(g) / features;
  float projection = Sum(g * norm[k]) / features;
  dx[k] = inv[blockIdx.x] * (g - mean - norm[k] * projection);
}

__global__ void ParamGrad(const float *grad, const float *norm, float *dg,
                          float *db, int n) {
  int j = threadIdx.x;
  float a = 0, b = 0;
  for (int i = 0; i < n; ++i) {
    int k = i * features + j;
    a += grad[k] * norm[k];
    b += grad[k];
  }
  dg[j] = a;
  db[j] = b;
}

__global__ void SoftmaxCe(const float *logits, const float *labels, float *loss,
                          float *pred, float *grad) {
  __shared__ float best[features];
  __shared__ int index[features];
  int i = blockIdx.x;
  int j = threadIdx.x;
  int k = i * classes + j;
  float value = j < classes ? logits[k] : -CUDART_INF_F;
  best[j] = value;
  index[j] = j;
  __syncthreads();
  for (int step = features / 2; step > 0; step /= 2) {
    if (j < step && best[j + step] > best[j]) {
      best[j] = best[j + step];
      index[j] = index[j + step];
    }
    __syncthreads();
  }
  float ex = expf(value - best[0]);
  float total = Sum(ex);
  if (j == 0) {
    pred[i] = index[0];
  }
  if (labels && j < classes) {
    int target = static_cast<int>(labels[i]);
    grad[k] = (ex / total - (j == target)) / gridDim.x;
    if (j == target) {
      loss[i] = logf(total) - (value - best[0]);
    }
  }
}

__device__ int TopLeft(int i, int side) {
  return (i / (side / 2)) * 2 * side + (i % (side / 2)) * 2;
}

__global__ void ReluPool(const float *input, float *out, float *arg, int side,
                         int pool, int size) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= size) {
    return;
  }
  if (pool == 1) {
    out[i] = fmaxf(input[i], 0.0f);
    return;
  }
  int base = TopLeft(i, side);
  float best = 0;
  int pos = -1;
  for (int j = 0; j < 4; ++j) {
    float v = input[base + j / 2 * side + j % 2];
    if (v > best) {
      best = v;
      pos = j;
    }
  }
  out[i] = best;
  arg[i] = pos;
}

__global__ void PoolGrad(const float *grad, const float *arg, float *out,
                         int side, int pool, int size) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= size) {
    return;
  }
  if (pool == 1) {
    out[i] = arg[i] > 0 ? grad[i] : 0;
    return;
  }
  int base = TopLeft(i, side);
  for (int j = 0; j < 4; ++j) {
    out[base + j / 2 * side + j % 2] = arg[i] == j ? grad[i] : 0;
  }
}

__global__ void Adam(float *weights, const float *grads, float *m, float *v,
                     float correction1, float correction2, float lr,
                     int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    float g = grads[i];
    m[i] = 0.9f * m[i] + 0.1f * g;
    v[i] = 0.999f * v[i] + 0.001f * g * g;
    weights[i] -=
        lr * (m[i] / correction1) / (sqrtf(v[i] / correction2) + 1e-8f);
  }
}
}  // namespace

void Activate(const float *input, float *out, float *arg, int side, int pool,
              int size) {
  ReluPool<<<(size + 255) / 256, 256>>>(input, out, arg, side, pool, size);
  Check(cudaGetLastError());
}
void ActivationGrad(const float *grad, const float *arg, float *out, int side,
                    int pool, int size) {
  PoolGrad<<<(size + 255) / 256, 256>>>(grad, arg, out, side, pool, size);
  Check(cudaGetLastError());
}
void Normalize(const float *x, const float *gamma, const float *beta,
               float *norm, float *inv, float *out, int n) {
  LayerNorm<<<n, features>>>(x, gamma, beta, norm, inv, out);
  Check(cudaGetLastError());
}
void NormGrad(const float *grad, const float *norm, const float *inv,
              const float *gamma, float *dx, float *dg, float *db, int n) {
  InputGrad<<<n, features>>>(grad, norm, inv, gamma, dx);
  Check(cudaGetLastError());
  ParamGrad<<<1, features>>>(grad, norm, dg, db, n);
  Check(cudaGetLastError());
}
void Classify(const float *logits, const float *labels, float *loss,
              float *pred, float *grad, int n) {
  SoftmaxCe<<<n, features>>>(logits, labels, loss, pred, grad);
  Check(cudaGetLastError());
}
void Net::Update(int step, float lr) {
  Adam<<<(count + 255) / 256, 256>>>(d_weights.data, d_grads.data, d_first.data,
                                     d_second.data, 1.0f - powf(0.9f, step),
                                     1.0f - powf(0.999f, step), lr, count);
  Check(cudaGetLastError());
}

namespace {
__global__ void Convert(const unsigned char *input, float *output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  output[i] = (static_cast<float>(input[i]) - 127.5f) / 127.5f;
}
}  // namespace

void Unpack(const unsigned char *input, float *output, int n) {
  Convert<<<n * pixels / 256, 256>>>(input, output);
  Check(cudaGetLastError());
}
