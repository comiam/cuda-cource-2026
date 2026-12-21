#include <cmath>
#include <random>

#include "model.h"
#include "operations.h"

void InitParameters(Parameters &params, unsigned seed) {
  std::mt19937 gen(seed);
  // Xavier Normal: both layers have fan_in + fan_out = 1 + hidden_size.
  float sigma = sqrtf(2.0f / (1 + hidden_size));
  std::normal_distribution<float> dist(0.0f, sigma);

  float h_w1[hidden_size];
  float h_w2[hidden_size];
  for (int i = 0; i < hidden_size; ++i) {
    h_w1[i] = dist(gen);
    h_w2[i] = dist(gen);
  }

  CudaCheck(
      cudaMemcpy(params.d_w1.data, h_w1, sizeof(h_w1), cudaMemcpyHostToDevice),
      "copy w1");
  CudaCheck(
      cudaMemcpy(params.d_w2.data, h_w2, sizeof(h_w2), cudaMemcpyHostToDevice),
      "copy w2");
  CudaCheck(cudaMemset(params.d_b1.data, 0, hidden_size * sizeof(float)),
            "zero b1");
  CudaCheck(cudaMemset(params.d_b2.data, 0, sizeof(float)), "zero b2");
}

__global__ void Linear1(const float *d_x, const float *d_weights,
                        const float *d_bias, float *d_z, int batch) {
  int j = threadIdx.x;
  int i = blockIdx.y * blockDim.y + threadIdx.y;
  if (i >= batch) {
    return;
  }

  d_z[i * hidden_size + j] = d_x[i] * d_weights[j] + d_bias[j];
}

void ForwardLinear1(const Parameters &params, const float *d_x, float *d_z,
                    int batch) {
  dim3 threads(hidden_size, 8);
  dim3 blocks(1, (batch + threads.y - 1) / threads.y);

  Linear1<<<blocks, threads>>>(d_x, params.d_w1.data, params.d_b1.data, d_z,
                               batch);
  CudaCheck(cudaGetLastError(), "Linear1");
}

void ForwardTanh(const TanhLayer &layer, const float *d_z, float *d_h,
                 int batch) {
  // Only the first batch rows contain the current examples.
  CudnnCheck(cudnnSetTensor4dDescriptor(layer.tensor, CUDNN_TENSOR_NCHW,
                                        CUDNN_DATA_FLOAT, batch, hidden_size, 1,
                                        1));

  float alpha = 1.0f;
  float beta = 0.0f;
  CudnnCheck(cudnnActivationForward(layer.handle, layer.activation, &alpha,
                                    layer.tensor, d_z, &beta, layer.tensor,
                                    d_h));
}

__global__ void Linear2(const float *d_h, const float *d_weights,
                        const float *d_bias, float *d_prediction, int batch) {
  int j = threadIdx.x;
  int i = blockIdx.y * blockDim.y + threadIdx.y;

  float sum = 0.0f;
  if (i < batch) {
    sum = d_h[i * hidden_size + j] * d_weights[j];
  }

  // Each half-warp sums one row. Keep padding threads in the shuffle.
  for (int step = hidden_size / 2; step > 0; step /= 2) {
    sum += __shfl_down_sync(0xffffffff, sum, step, hidden_size);
  }

  if (j == 0 && i < batch) {
    d_prediction[i] = sum + d_bias[0];
  }
}

void ForwardLinear2(const Parameters &params, const float *d_h,
                    float *d_prediction, int batch) {
  dim3 threads(hidden_size, 8);
  dim3 blocks(1, (batch + threads.y - 1) / threads.y);

  Linear2<<<blocks, threads>>>(d_h, params.d_w2.data, params.d_b2.data,
                               d_prediction, batch);
  CudaCheck(cudaGetLastError(), "Linear2");
}

void Forward(const Parameters &p, const TanhLayer &layer, Buffers &buf,
             const float *d_x, int n) {
  ForwardLinear1(p, d_x, buf.d_z.data, n);
  ForwardTanh(layer, buf.d_z.data, buf.d_h.data, n);
  ForwardLinear2(p, buf.d_h.data, buf.d_prediction.data, n);
}
