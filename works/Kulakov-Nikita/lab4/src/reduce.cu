#include <algorithm>

#include "cuda_check.h"
#include "reduce.h"

namespace lab4 {
namespace {

__global__ void ReduceFirst(const float *input, int count, float *partial) {
  __shared__ float values[reduce_block];

  int index = blockIdx.x * blockDim.x + threadIdx.x;
  float sum = 0.0f;
  while (index < count) {
    sum += input[index];
    index += blockDim.x * gridDim.x;
  }
  values[threadIdx.x] = sum;
  __syncthreads();

  for (int step = blockDim.x / 2; step > 0; step >>= 1) {
    if (threadIdx.x < step) {
      values[threadIdx.x] += values[threadIdx.x + step];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    partial[blockIdx.x] = values[0];
  }
}

__global__ void ReduceLast(const float *partial, int count, float scale,
                           float *output) {
  __shared__ float values[reduce_block];

  float sum = 0.0f;
  for (int i = threadIdx.x; i < count; i += blockDim.x) {
    sum += partial[i];
  }
  values[threadIdx.x] = sum;
  __syncthreads();

  for (int step = blockDim.x / 2; step > 0; step >>= 1) {
    if (threadIdx.x < step) {
      values[threadIdx.x] += values[threadIdx.x + step];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    *output = values[0] * scale;
  }
}

}  // namespace

int ReducePartialCount(int count) {
  if (count <= 0) {
    return 0;
  }
  return std::min((count + reduce_block - 1) / reduce_block, reduce_grid_limit);
}

void ReduceSum(const float *input, int count, float scale, float *partial,
               float *output) {
  if (count <= 0) {
    throw std::invalid_argument("ReduceSum requires count > 0");
  }
  int blocks = ReducePartialCount(count);
  ReduceFirst<<<blocks, reduce_block>>>(input, count, partial);
  CUDA_CHECK(cudaGetLastError());
  ReduceLast<<<1, reduce_block>>>(partial, blocks, scale, output);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace lab4
