#include "network.h"
#include "ops.h"

namespace {
constexpr int threads = 256;

__global__ void ScanBlocks(const int *input, int *offsets, int *sums, int n) {
  __shared__ int values[threads];
  int j = threadIdx.x;
  int i = blockIdx.x * threads + j;
  int value = i < n ? input[i] : 0;
  values[j] = value;
  __syncthreads();
  for (int step = 1; step < threads; step *= 2) {
    int add = j >= step ? values[j - step] : 0;
    __syncthreads();
    values[j] += add;
    __syncthreads();
  }
  if (i < n) {
    offsets[i] = values[j] - value;
  }
  if (j == threads - 1) {
    sums[blockIdx.x] = values[j];
  }
}

__global__ void AddOffsets(int *offsets, const int *base, int n) {
  int i = blockIdx.x * threads + threadIdx.x;
  if (i < n) {
    offsets[i] += base[blockIdx.x];
  }
}

__global__ void Scatter(const int *mask, const int *offsets, int *out, int n) {
  int i = blockIdx.x * threads + threadIdx.x;
  if (i < n && mask[i]) {
    out[offsets[i]] = i;
  }
  if (i == n - 1) {
    out[n] = offsets[i] + mask[i];
  }
}

void Scan(const int *input, int *offsets, int *scratch, int n) {
  int blocks = (n + threads - 1) / threads;
  ScanBlocks<<<blocks, threads>>>(input, offsets, scratch, n);
  Check(cudaGetLastError());
  if (blocks > 1) {
    int *base = scratch + blocks;
    Scan(scratch, base, base + blocks, blocks);
    AddOffsets<<<blocks, threads>>>(offsets, base, n);
    Check(cudaGetLastError());
  }
}
}  // namespace

std::vector<int> Compact(const std::vector<int> &mask, int repeats, float &us) {
  int n = static_cast<int>(mask.size());
  us = 0;
  if (n == 0) {
    return {};
  }
  int blocks = (n + threads - 1) / threads;
  int *d_mask = nullptr;
  Check(cudaMalloc(&d_mask, (3 * n + 1 + 4 * blocks) * sizeof(int)));
  int *d_offsets = d_mask + n;
  int *d_out = d_offsets + n;
  int *scratch = d_out + n + 1;
  Check(
      cudaMemcpy(d_mask, mask.data(), n * sizeof(int), cudaMemcpyHostToDevice));
  cudaEvent_t start, stop;
  Check(cudaEventCreate(&start));
  Check(cudaEventCreate(&stop));
  for (int i = 0; i <= repeats; ++i) {
    if (i == 1) {
      Check(cudaEventRecord(start));
    }
    Scan(d_mask, d_offsets, scratch, n);
    Scatter<<<blocks, threads>>>(d_mask, d_offsets, d_out, n);
    Check(cudaGetLastError());
  }
  Check(cudaEventRecord(stop));
  Check(cudaEventSynchronize(stop));
  Check(cudaEventElapsedTime(&us, start, stop));
  us *= 1000.0f / repeats;
  int count;
  Check(cudaMemcpy(&count, d_out + n, sizeof(int), cudaMemcpyDeviceToHost));
  std::vector<int> result(count);
  if (count) {
    Check(cudaMemcpy(result.data(), d_out, count * sizeof(int),
                     cudaMemcpyDeviceToHost));
  }
  Check(cudaEventDestroy(start));
  Check(cudaEventDestroy(stop));
  Check(cudaFree(d_mask));
  return result;
}
