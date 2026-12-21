#include <cmath>
#include <stdexcept>
#include <string>

#include "sobel.h"

namespace {

__device__ std::size_t Offset(int x, int y, int stride) {
  return static_cast<std::size_t>(y) * stride + x;
}

__device__ unsigned char ReadPixel(const unsigned char* input, int x, int y,
                                   int width, int height) {
  if (x < 0 || x >= width || y < 0 || y >= height) {
    return 0;
  }
  return input[Offset(x, y, width)];
}

__device__ bool Interior(int x, int y, int width, int height) {
  return x > 0 && x < width - 1 && y > 0 && y < height - 1;
}

__device__ unsigned char RoundMagnitude(int gx, int gy) {
  const int magnitude =
      static_cast<int>(sqrtf(static_cast<float>(gx * gx + gy * gy)) + 0.5f);
  return magnitude > 255 ? 255 : magnitude;
}

// The center has zero weight in both masks.
__device__ unsigned char Magnitude(const unsigned char* center, int stride) {
  const auto* top = center - stride;
  const auto* bottom = center + stride;
  const int gx =
      top[1] - top[-1] + 2 * (center[1] - center[-1]) + bottom[1] - bottom[-1];
  const int gy =
      bottom[-1] + 2 * bottom[0] + bottom[1] - top[-1] - 2 * top[0] - top[1];
  return RoundMagnitude(gx, gy);
}

struct RowTerms {
  int difference;
  int weighted_sum;
};

__device__ RowTerms ReadRow(const unsigned char* center) {
  const int left = center[-1];
  const int right = center[1];
  return {right - left, left + 2 * center[0] + right};
}

__device__ unsigned char FromRows(RowTerms top, RowTerms middle,
                                  RowTerms bottom) {
  return RoundMagnitude(
      top.difference + 2 * middle.difference + bottom.difference,
      bottom.weighted_sum - top.weighted_sum);
}

__global__ void SobelGlobalSliding(const unsigned char* input,
                                   unsigned char* output, int width, int height,
                                   int row_offset) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = row_offset + 2 * (blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= width || y >= height) {
    return;
  }
  const auto index = Offset(x, y, width);
  const auto* center = input + index;
  if (Interior(x, y, width, height) && Interior(x, y + 1, width, height)) {
    const auto row0 = ReadRow(center - width);
    const auto row1 = ReadRow(center);
    const auto row2 = ReadRow(center + width);
    const auto row3 = ReadRow(center + static_cast<std::size_t>(2) * width);
    output[index] = FromRows(row0, row1, row2);
    output[index + width] = FromRows(row1, row2, row3);
    return;
  }
  output[index] = Interior(x, y, width, height) ? Magnitude(center, width) : 0;
  if (y + 1 < height) {
    output[index + width] = Interior(x, y + 1, width, height)
                                ? Magnitude(center + width, width)
                                : 0;
  }
}

__global__ void SobelGlobal(const unsigned char* input, unsigned char* output,
                            int width, int height, int row_offset) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = row_offset + blockIdx.y * blockDim.y + threadIdx.y;
  if (x < width && y < height) {
    const auto index = Offset(x, y, width);
    output[index] =
        Interior(x, y, width, height) ? Magnitude(input + index, width) : 0;
  }
}

__device__ void LoadLinear(unsigned char* tile, const unsigned char* input,
                           int origin_x, int origin_y, int width, int height) {
  const int stride = blockDim.x + 2;
  const int cells = stride * (blockDim.y + 2);
  const int threads = blockDim.x * blockDim.y;
  const int first = threadIdx.y * blockDim.x + threadIdx.x;
  for (int i = first; i < cells; i += threads) {
    tile[i] = ReadPixel(input, origin_x + i % stride - 1,
                        origin_y + i / stride - 1, width, height);
  }
}

__device__ void LoadRows(unsigned char* tile, const unsigned char* input,
                         int origin_x, int origin_y, int width, int height) {
  const int stride = blockDim.x + 2;
  const int rows = blockDim.y + 2;
  const int step_x = blockDim.x;
  const int step_y = blockDim.y;
  for (int sy = threadIdx.y; sy < rows; sy += step_y) {
    for (int sx = threadIdx.x; sx < stride; sx += step_x) {
      tile[sy * stride + sx] =
          ReadPixel(input, origin_x + sx - 1, origin_y + sy - 1, width, height);
    }
  }
}

template <bool load_by_row>
__global__ void SobelShared(const unsigned char* input, unsigned char* output,
                            int width, int height, int row_offset) {
  extern __shared__ unsigned char tile[];
  const int origin_x = blockIdx.x * blockDim.x;
  const int origin_y = row_offset + blockIdx.y * blockDim.y;
  if constexpr (load_by_row) {
    LoadRows(tile, input, origin_x, origin_y, width, height);
  } else {
    LoadLinear(tile, input, origin_x, origin_y, width, height);
  }
  __syncthreads();

  const int x = origin_x + threadIdx.x;
  const int y = origin_y + threadIdx.y;
  if (x < width && y < height) {
    const int stride = blockDim.x + 2;
    const auto* center = tile + (threadIdx.y + 1) * stride + threadIdx.x + 1;
    output[Offset(x, y, width)] =
        Interior(x, y, width, height) ? Magnitude(center, stride) : 0;
  }
}

void LaunchGrid(const DeviceImage& input, const DeviceImage& output, int width,
                int height, Filter filter, dim3 block, dim3 grid,
                int row_offset) {
  const auto bytes = (block.x + 2) * (block.y + 2);
  switch (filter) {
    case Filter::kGlobal:
      SobelGlobal<<<grid, block>>>(input.Data(), output.Data(), width, height,
                                   row_offset);
      break;
    case Filter::kGlobalSliding:
      SobelGlobalSliding<<<grid, block>>>(input.Data(), output.Data(), width,
                                          height, row_offset);
      break;
    case Filter::kSharedLinear:
      SobelShared<false><<<grid, block, bytes>>>(input.Data(), output.Data(),
                                                 width, height, row_offset);
      break;
    case Filter::kSharedRows:
      SobelShared<true><<<grid, block, bytes>>>(input.Data(), output.Data(),
                                                width, height, row_offset);
      break;
  }
  CheckCuda(cudaGetLastError(), "Sobel launch");
}

}  // namespace

void CheckCuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

DeviceImage::DeviceImage(std::size_t bytes) : bytes_(bytes) {
  CheckCuda(cudaMalloc(&data_, bytes_), "cudaMalloc");
}

DeviceImage::~DeviceImage() { cudaFree(data_); }

void DeviceImage::Upload(const unsigned char* input) const {
  CheckCuda(cudaMemcpy(data_, input, bytes_, cudaMemcpyHostToDevice), "H2D");
}

void DeviceImage::Download(unsigned char* output) const {
  CheckCuda(cudaMemcpy(output, data_, bytes_, cudaMemcpyDeviceToHost), "D2H");
}

void LaunchSobel(const DeviceImage& input, const DeviceImage& output, int width,
                 int height, Filter filter, dim3 block) {
  const int rows_per_block =
      filter == Filter::kGlobalSliding ? 2 * block.y : block.y;
  const int max_rows = 65535 * rows_per_block;
  // CUDA limits grid.y to 65535 blocks.
  for (int start = 0; start < height;) {
    const int remaining = height - start;
    const int rows = remaining < max_rows ? remaining : max_rows;
    const dim3 grid((width + block.x - 1) / block.x,
                    (rows + rows_per_block - 1) / rows_per_block);
    LaunchGrid(input, output, width, height, filter, block, grid, start);
    start += rows;
  }
}
