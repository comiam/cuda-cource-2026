#include "model.h"
#include "operations.h"

namespace {

__global__ void MseMap(const float *d_prediction, const float *d_target,
                       float *d_errors, float *d_grad_y, int batch) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < batch) {
    float diff = d_prediction[i] - d_target[i];
    d_errors[i] = diff * diff;
    d_grad_y[i] = 2.0f * diff / batch;
  }
}

__device__ float WarpSum(float sum) {
  for (int step = 16; step > 0; step /= 2) {
    sum += __shfl_down_sync(0xffffffff, sum, step);
  }
  return sum;
}

__device__ float BlockSum(float sum) {
  constexpr int warps = reduce_threads / 32;
  __shared__ float sums[warps];
  int lane = threadIdx.x % 32;
  int warp = threadIdx.x / 32;

  sum = WarpSum(sum);
  if (lane == 0) {
    sums[warp] = sum;
  }
  __syncthreads();

  // Only thread 0 needs the full block sum.
  if (warp == 0) {
    sum = lane < warps ? sums[lane] : 0.0f;
    sum = WarpSum(sum);
  }
  return sum;
}

__global__ void Reduce(const float *d_input, float *d_output, int n,
                       int divisor) {
  float sum = 0.0f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x) {
    sum += d_input[i];
  }

  sum = BlockSum(sum);
  if (threadIdx.x == 0) {
    d_output[blockIdx.x] = sum / divisor;
  }
}

int BlockCount(int batch) {
  if (batch <= 0) {
    throw std::invalid_argument("MSE requires a non-empty batch");
  }
  return 1 + (batch - 1) / reduce_threads;
}

}  // namespace

void ReduceMean(const float *d_input, float *d_partial, float *d_loss,
                int batch) {
  int blocks = BlockCount(batch);
  if (blocks == 1) {
    Reduce<<<1, reduce_threads>>>(d_input, d_loss, batch, batch);
  } else {
    Reduce<<<blocks, reduce_threads>>>(d_input, d_partial, batch, 1);
    CudaCheck(cudaGetLastError(), "Reduce partial");
    Reduce<<<1, reduce_threads>>>(d_partial, d_loss, blocks, batch);
  }
  CudaCheck(cudaGetLastError(), "Reduce mean");
}

void ComputeMse(const float *d_prediction, const float *d_target,
                float *d_errors, float *d_grad_y, float *d_partial,
                float *d_loss, int batch) {
  int blocks = BlockCount(batch);
  MseMap<<<blocks, reduce_threads>>>(d_prediction, d_target, d_errors, d_grad_y,
                                     batch);
  CudaCheck(cudaGetLastError(), "MseMap");
  ReduceMean(d_errors, d_partial, d_loss, batch);
}
