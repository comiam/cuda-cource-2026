#include "model.h"
#include "operations.h"

namespace {

__global__ void HiddenGrad(const float *d_grad_y, const float *d_w2,
                           float *d_grad_h, int n) {
  int j = threadIdx.x;
  int i = blockIdx.y * blockDim.y + threadIdx.y;
  if (i < n) {
    d_grad_h[i * hidden_size + j] = d_grad_y[i] * d_w2[j];
  }
}

__device__ void ReduceColumns(float shared_dw1[][hidden_size],
                              float shared_db1[][hidden_size],
                              float shared_dw2[][hidden_size],
                              float *shared_db2) {
  int j = threadIdx.x;
  int y = threadIdx.y;
  __syncthreads();
  for (int step = 8; step > 0; step /= 2) {
    if (y < step) {
      shared_dw1[y][j] += shared_dw1[y + step][j];
      shared_db1[y][j] += shared_db1[y + step][j];
      shared_dw2[y][j] += shared_dw2[y + step][j];
      if (j == 0) {
        shared_db2[y] += shared_db2[y + step];
      }
    }
    __syncthreads();
  }
}

// Each column belongs to one neuron. Rows split the batch between threads.
__global__ void WeightGrad(const float *d_x, const float *d_h,
                           const float *d_grad_y, const float *d_grad_z, int n,
                           float *d_grad_w1, float *d_grad_b1, float *d_grad_w2,
                           float *d_grad_b2) {
  __shared__ float shared_dw1[16][hidden_size];
  __shared__ float shared_db1[16][hidden_size];
  __shared__ float shared_dw2[16][hidden_size];
  __shared__ float shared_db2[16];
  int j = threadIdx.x;
  int y = threadIdx.y;
  float sum_dw1 = 0, sum_db1 = 0;
  float sum_dw2 = 0, sum_db2 = 0;
  for (int i = y; i < n; i += 16) {
    int index = i * hidden_size + j;
    sum_dw1 += d_grad_z[index] * d_x[i];
    sum_db1 += d_grad_z[index];
    sum_dw2 += d_h[index] * d_grad_y[i];
    sum_db2 += d_grad_y[i];
  }
  shared_dw1[y][j] = sum_dw1;
  shared_db1[y][j] = sum_db1;
  shared_dw2[y][j] = sum_dw2;
  if (j == 0) {
    shared_db2[y] = sum_db2;
  }
  ReduceColumns(shared_dw1, shared_db1, shared_dw2, shared_db2);
  if (y == 0) {
    d_grad_w1[j] = shared_dw1[0][j];
    d_grad_b1[j] = shared_db1[0][j];
    d_grad_w2[j] = shared_dw2[0][j];
    if (j == 0) {
      d_grad_b2[0] = shared_db2[0];
    }
  }
}

__global__ void Sgd(float *d_w1, float *d_b1, float *d_w2, float *d_b2,
                    const float *d_grad_w1, const float *d_grad_b1,
                    const float *d_grad_w2, const float *d_grad_b2, float lr) {
  int j = threadIdx.x;
  d_w1[j] -= lr * d_grad_w1[j];
  d_b1[j] -= lr * d_grad_b1[j];
  d_w2[j] -= lr * d_grad_w2[j];
  if (j == 0) {
    d_b2[0] -= lr * d_grad_b2[0];
  }
}

}  // namespace

void Backward(const Parameters &p, const TanhLayer &layer, Buffers &buf,
              const float *d_x, Parameters &grad, int n) {
  dim3 threads(hidden_size, 8);
  dim3 blocks(1, (n + 7) / 8);
  HiddenGrad<<<blocks, threads>>>(buf.d_grad_y.data, p.d_w2.data,
                                  buf.d_grad_h.data, n);
  CudaCheck(cudaGetLastError(), "HiddenGrad");

  // ForwardTanh set the tensor descriptor for this batch.
  float alpha = 1.0f;
  float beta = 0.0f;
  CudnnCheck(cudnnActivationBackward(
      layer.handle, layer.activation, &alpha, layer.tensor, buf.d_h.data,
      layer.tensor, buf.d_grad_h.data, layer.tensor, buf.d_z.data, &beta,
      layer.tensor, buf.d_grad_z.data));

  WeightGrad<<<1, dim3(hidden_size, 16)>>>(
      d_x, buf.d_h.data, buf.d_grad_y.data, buf.d_grad_z.data, n,
      grad.d_w1.data, grad.d_b1.data, grad.d_w2.data, grad.d_b2.data);
  CudaCheck(cudaGetLastError(), "WeightGrad");
}

void Update(Parameters &p, const Parameters &grad, float lr) {
  Sgd<<<1, hidden_size>>>(p.d_w1.data, p.d_b1.data, p.d_w2.data, p.d_b2.data,
                          grad.d_w1.data, grad.d_b1.data, grad.d_w2.data,
                          grad.d_b2.data, lr);
  CudaCheck(cudaGetLastError(), "Sgd");
}
