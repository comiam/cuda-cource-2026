#include <algorithm>
#include <array>
#include <cfloat>
#include <utility>

#include "device.h"
#include "ops.h"

#ifndef LAB5_VECTOR_INPUT
#define LAB5_VECTOR_INPUT 1
#endif

namespace {

constexpr int block_size = 256;
constexpr int warp_size = 32;
constexpr unsigned full_warp_mask = 0xffffffffu;
constexpr float norm_epsilon = 1.0e-5f;

int Blocks(int count) { return (count - 1) / block_size + 1; }

__device__ float Pixel(unsigned char value) {
  return value * (2.0f / 255.0f) - 1.0f;
}

__global__ void ScalarInput(const unsigned char* pixels, float* input,
                            int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    input[i] = Pixel(pixels[i]);
  }
}

__global__ void VectorInput(const uchar4* pixels, float4* input, int words) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < words) {
    const uchar4 value = pixels[i];
    input[i] = make_float4(Pixel(value.x), Pixel(value.y), Pixel(value.z),
                           Pixel(value.w));
  }
}

__global__ void ChannelMap(float* values, const float* bias, int count,
                           int channels, int spatial, bool relu) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    const float z = values[i] + (bias ? bias[i / spatial % channels] : 0.0f);
    values[i] = relu ? fmaxf(0.0f, z) : z;
  }
}

__global__ void ReluGradMap(const float* output, float* gradient, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count && output[i] <= 0) {
    gradient[i] = 0;
  }
}

__device__ float WarpSum(float value) {
  for (int step = warp_size / 2; step > 0; step /= 2) {
    value += __shfl_xor_sync(full_warp_mask, value, step);
  }
  return value;
}

__device__ float WarpMax(float value) {
  for (int step = warp_size / 2; step > 0; step /= 2) {
    value = fmaxf(value, __shfl_xor_sync(full_warp_mask, value, step));
  }
  return value;
}

__global__ void NormRows(const float* x, const float* gamma, const float* beta,
                         float* y, float* stats) {
  const int lane = threadIdx.x;
  const int row = blockIdx.x;
  const int offset = row * feature_count;
  float sum = 0;
  for (int i = lane; i < feature_count; i += warp_size) {
    sum += x[offset + i];
  }
  const float mean = WarpSum(sum) / feature_count;
  float squares = 0;
  for (int i = lane; i < feature_count; i += warp_size) {
    const float delta = x[offset + i] - mean;
    squares += delta * delta;
  }
  const float inv = rsqrtf(WarpSum(squares) / feature_count + norm_epsilon);
  for (int i = lane; i < feature_count; i += warp_size) {
    y[offset + i] = gamma[i] * ((x[offset + i] - mean) * inv) + beta[i];
  }
  if (lane == 0) {
    stats[2 * row] = mean;
    stats[2 * row + 1] = inv;
  }
}

__global__ void NormInputGradient(const float* x, const float* gamma,
                                  const float* dy, const float* stats,
                                  float* dx) {
  const int lane = threadIdx.x;
  const int row = blockIdx.x;
  const int offset = row * feature_count;
  const float mean = stats[2 * row];
  const float inv = stats[2 * row + 1];
  float sum = 0;
  float product = 0;
  for (int i = lane; i < feature_count; i += warp_size) {
    const float dh = dy[offset + i] * gamma[i];
    sum += dh;
    product += dh * ((x[offset + i] - mean) * inv);
  }
  const float average = WarpSum(sum) / feature_count;
  const float weighted = WarpSum(product) / feature_count;
  for (int i = lane; i < feature_count; i += warp_size) {
    const float h = (x[offset + i] - mean) * inv;
    dx[offset + i] = inv * (dy[offset + i] * gamma[i] - average - h * weighted);
  }
}

__global__ void NormParameterGradient(const float* x, const float* dy,
                                      const float* stats, float* dgamma,
                                      float* dbeta, int n) {
  const int col = threadIdx.x;
  float g = 0;
  float b = 0;
  for (int row = 0; row < n; ++row) {
    const int i = row * feature_count + col;
    const float h = (x[i] - stats[2 * row]) * stats[2 * row + 1];
    g += dy[i] * h;
    b += dy[i];
  }
  dgamma[col] = g;
  dbeta[col] = b;
}

__global__ void SoftmaxLoss(const float* logits, const int* labels, float* loss,
                            int* prediction, float* dx, int n) {
  const int row = blockIdx.x;
  const int lane = threadIdx.x;
  const float* values = logits + row * class_count;
  float peak = -FLT_MAX;
  for (int i = lane; i < class_count; i += warp_size) {
    peak = fmaxf(peak, values[i]);
  }
  peak = WarpMax(peak);
  float sum = 0;
  for (int i = lane; i < class_count; i += warp_size) {
    sum += expf(values[i] - peak);
  }
  sum = WarpSum(sum);
  const int label = labels[row];
  if (lane == 0) {
    int best = 0;
    for (int i = 1; i < class_count; ++i) {
      if (values[i] > values[best]) {
        best = i;
      }
    }
    prediction[row] = best;
    loss[row] = (peak - values[label]) + logf(sum);
  }
  if (dx) {
    for (int i = lane; i < class_count; i += warp_size) {
      dx[row * class_count + i] =
          (expf(values[i] - peak) / sum - (i == label)) / n;
    }
  }
}

__global__ void BatchStats(const float* loss, const int* prediction,
                           const int* labels, float* stats, int n) {
  float sum = 0;
  float correct = 0;
  for (int i = threadIdx.x; i < n; i += warp_size) {
    sum += loss[i];
    correct += prediction[i] == labels[i];
  }
  sum = WarpSum(sum);
  correct = WarpSum(correct);
  if (threadIdx.x == 0) {
    stats[0] += sum;
    stats[1] += correct;
  }
}

__global__ void AdamMap(float* w, const float* grad, float* first,
                        float* second, int count, float lr, float correction1,
                        float correction2) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    const float g = grad[i];
    first[i] = 0.9f * first[i] + 0.1f * g;
    second[i] = 0.999f * second[i] + 0.001f * g * g;
    w[i] -= lr * (first[i] / correction1) /
            (sqrtf(second[i] / correction2) + 1.0e-8f);
  }
}

__global__ void ErrorMask(const int* prediction, const int* labels, int* mask,
                          int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    mask[i] = prediction[i] != labels[i];
  }
}

__global__ void ScanBlocks(const int* input, int* prefix, int count,
                           int* totals) {
  __shared__ int row[block_size];
  const int lane = threadIdx.x;
  const int i = blockIdx.x * block_size + lane;
  row[lane] = i < count ? input[i] : 0;
  __syncthreads();
  for (int stride = 1; stride < block_size; stride *= 2) {
    const int end = (lane + 1) * 2 * stride - 1;
    if (end < block_size) {
      row[end] += row[end - stride];
    }
    __syncthreads();
  }
  if (lane == 0) {
    totals[blockIdx.x] = row[block_size - 1];
    row[block_size - 1] = 0;
  }
  __syncthreads();
  for (int stride = block_size / 2; stride > 0; stride /= 2) {
    const int end = (lane + 1) * 2 * stride - 1;
    if (end < block_size) {
      const int left = row[end - stride];
      row[end - stride] = row[end];
      row[end] += left;
    }
    __syncthreads();
  }
  if (i < count) {
    prefix[i] = row[lane];
  }
}

__global__ void AddOffsets(int* prefix, const int* offsets, int count) {
  const int i = blockIdx.x * block_size + threadIdx.x;
  if (i < count) {
    prefix[i] += offsets[blockIdx.x];
  }
}

__global__ void Scatter(const int* mask, const int* prefix, int* positions,
                        int* total, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && mask[i]) {
    positions[prefix[i]] = i;
  }
  if (i == n - 1) {
    *total = prefix[i] + mask[i];
  }
}

void Scan(const int* input, int* prefix, int count, int* scratch) {
  const int blocks = Blocks(count);
  ScanBlocks<<<blocks, block_size>>>(input, prefix, count, scratch);
  Cuda(cudaGetLastError());
  if (blocks > 1) {
    int* offsets = scratch + blocks;
    Scan(scratch, offsets, blocks, offsets + blocks);
    AddOffsets<<<blocks, block_size>>>(prefix, offsets, count);
    Cuda(cudaGetLastError());
  }
}

auto MakeEvent() {
  cudaEvent_t event = nullptr;
  Cuda(cudaEventCreate(&event));
  return std::unique_ptr<std::remove_pointer_t<cudaEvent_t>,
                         decltype(&cudaEventDestroy)>(event, cudaEventDestroy);
}

}  // namespace

void Normalize(const unsigned char* pixels, float* input, int count) {
  if (LAB5_VECTOR_INPUT) {
    VectorInput<<<Blocks(count / 4), block_size>>>(
        reinterpret_cast<const uchar4*>(pixels),
        reinterpret_cast<float4*>(input), count / 4);
  } else {
    ScalarInput<<<Blocks(count), block_size>>>(pixels, input, count);
  }
  Cuda(cudaGetLastError());
}

void BiasRelu(float* values, const float* bias, int count, int channels,
              int spatial, bool relu) {
  ChannelMap<<<Blocks(count), block_size>>>(values, bias, count, channels,
                                            spatial, relu);
  Cuda(cudaGetLastError());
}

void ReluGradient(const float* output, float* gradient, int count) {
  ReluGradMap<<<Blocks(count), block_size>>>(output, gradient, count);
  Cuda(cudaGetLastError());
}

void LayerNorm(const float* x, const float* gamma, const float* beta, float* y,
               float* stats, int n) {
  NormRows<<<n, warp_size>>>(x, gamma, beta, y, stats);
  Cuda(cudaGetLastError());
}

void LayerNormGrad(const float* x, const float* gamma, const float* dy,
                   const float* stats, float* dx, float* dgamma, float* dbeta,
                   int n) {
  NormInputGradient<<<n, warp_size>>>(x, gamma, dy, stats, dx);
  Cuda(cudaGetLastError());
  NormParameterGradient<<<1, feature_count>>>(x, dy, stats, dgamma, dbeta, n);
  Cuda(cudaGetLastError());
}

void CrossEntropy(const float* logits, const int* labels, float* loss,
                  int* prediction, float* dx, int n) {
  SoftmaxLoss<<<n, warp_size>>>(logits, labels, loss, prediction, dx, n);
  Cuda(cudaGetLastError());
}

void AccumulateStats(const float* loss, const int* prediction,
                     const int* labels, float* stats, int n) {
  BatchStats<<<1, warp_size>>>(loss, prediction, labels, stats, n);
  Cuda(cudaGetLastError());
}

void Adam(float* w, const float* grad, float* first, float* second, int count,
          float lr, float correction1, float correction2) {
  AdamMap<<<Blocks(count), block_size>>>(w, grad, first, second, count, lr,
                                         correction1, correction2);
  Cuda(cudaGetLastError());
}

void MarkErrors(const int* prediction, const int* labels, int* mask,
                int count) {
  ErrorMask<<<Blocks(count), block_size>>>(prediction, labels, mask, count);
  Cuda(cudaGetLastError());
}

CompactResult Compact(const int* mask, int count) {
  if (count == 0) {
    return {{}, 0.0f};
  }
  auto prefix = Device<int>(count);
  auto indices = Device<int>(count);
  auto scratch = Device<int>(2ull * count);
  const auto launch = [&] {
    Scan(mask, prefix.get(), count, scratch.get());
    Scatter<<<Blocks(count), block_size>>>(mask, prefix.get(), indices.get(),
                                           scratch.get(), count);
    Cuda(cudaGetLastError());
  };
  const auto begin = MakeEvent();
  const auto end = MakeEvent();
  launch();
  std::array<float, 10> times;
  for (float& ms : times) {
    Cuda(cudaEventRecord(begin.get()));
    launch();
    Cuda(cudaEventRecord(end.get()));
    Cuda(cudaEventSynchronize(end.get()));
    Cuda(cudaEventElapsedTime(&ms, begin.get(), end.get()));
  }
  std::sort(times.begin(), times.end());
  int total = 0;
  Download(&total, scratch.get(), 1);
  std::vector<int> result(total);
  if (total) {
    Download(result.data(), indices.get(), total);
  }
  return {std::move(result), (times[4] + times[5]) * 0.5f};
}
