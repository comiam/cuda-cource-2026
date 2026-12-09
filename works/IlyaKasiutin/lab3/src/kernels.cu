#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "kernels.h"

namespace {

__device__ std::size_t RowIndex(int row, int col, int width) {
  return static_cast<std::size_t>(row) * width + col;
}

__device__ std::uint8_t SobelWindow(int top_left, int top, int top_right,
                                    int left, int right, int bottom_left,
                                    int bottom, int bottom_right) {
  const int gx =
      -top_left + top_right - 2 * left + 2 * right - bottom_left + bottom_right;
  const int gy =
      -top_left - 2 * top - top_right + bottom_left + 2 * bottom + bottom_right;
  const float grad_square = static_cast<float>(gx * gx + gy * gy);
  const int rounded = static_cast<int>(floorf(sqrtf(grad_square) + 0.5f));
  return static_cast<std::uint8_t>(rounded > 255 ? 255 : rounded);
}

__device__ std::uint8_t PixelOrZero(const std::uint8_t* gray, int width,
                                    int height, int x, int y) {
  if (x < 0 || x >= width || y < 0 || y >= height) {
    return 0;
  }
  return gray[RowIndex(y, x, width)];
}

template <int TileWidth>
__device__ __forceinline__ void StorePixel(const std::uint8_t tile[][TileWidth],
                                           std::uint8_t* output, int width,
                                           int height, int x, int y,
                                           int local_x, int local_y) {
  if (x >= width || y >= height) {
    return;
  }
  const std::size_t index = RowIndex(y, x, width);
  if (x == 0 || y == 0 || x + 1 == width || y + 1 == height) {
    output[index] = 0;
    return;
  }
  output[index] =
      SobelWindow(tile[local_y - 1][local_x - 1], tile[local_y - 1][local_x],
                  tile[local_y - 1][local_x + 1], tile[local_y][local_x - 1],
                  tile[local_y][local_x + 1], tile[local_y + 1][local_x - 1],
                  tile[local_y + 1][local_x], tile[local_y + 1][local_x + 1]);
}

__global__ void Grayscale(const std::uint8_t* rgb, std::uint8_t* gray,
                          int width, int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }
  const std::size_t index = RowIndex(y, x, width);
  const std::uint8_t* pixel = rgb + index * 3;
  const int gray_value =
      (299 * pixel[0] + 587 * pixel[1] + 114 * pixel[2] + 500) / 1000;
  gray[index] = static_cast<std::uint8_t>(gray_value);
}

__global__ void SobelGlobal(const std::uint8_t* gray, std::uint8_t* output,
                            int width, int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }
  const std::size_t index = RowIndex(y, x, width);
  if (x == 0 || y == 0 || x + 1 == width || y + 1 == height) {
    output[index] = 0;
    return;
  }
  const std::uint8_t* center = gray + index;
  output[index] = SobelWindow(
      center[-width - 1], center[-width], center[-width + 1], center[-1],
      center[1], center[width - 1], center[width], center[width + 1]);
}

template <int BlockWidth, int BlockHeight>
__global__ void SobelShared(const std::uint8_t* gray, std::uint8_t* output,
                            int width, int height) {
  constexpr int tile_width = BlockWidth + 2;
  constexpr int tile_height = BlockHeight + 2;
  __shared__ std::uint8_t tile[tile_height][tile_width];

  const int origin_x = blockIdx.x * BlockWidth;
  const int origin_y = blockIdx.y * BlockHeight;
  const int thread_index = threadIdx.y * BlockWidth + threadIdx.x;
  for (int cell = thread_index; cell < tile_width * tile_height;
       cell += BlockWidth * BlockHeight) {
    const int local_y = cell / tile_width;
    const int local_x = cell - local_y * tile_width;
    tile[local_y][local_x] = PixelOrZero(
        gray, width, height, origin_x + local_x - 1, origin_y + local_y - 1);
  }
  __syncthreads();

  StorePixel<tile_width>(tile, output, width, height, origin_x + threadIdx.x,
                         origin_y + threadIdx.y, threadIdx.x + 1,
                         threadIdx.y + 1);
}

template <int BlockWidth, int BlockHeight>
void LaunchShared(const std::uint8_t* gray, std::uint8_t* output, int width,
                  int height) {
  const dim3 block(BlockWidth, BlockHeight);
  const dim3 grid((width + BlockWidth - 1) / BlockWidth,
                  (height + BlockHeight - 1) / BlockHeight);
  SobelShared<BlockWidth, BlockHeight>
      <<<grid, block>>>(gray, output, width, height);
}

template <int BlockWidth, int BlockHeight>
__global__ void SobelRows(const std::uint8_t* gray, std::uint8_t* output,
                          int width, int height) {
  constexpr int output_height = BlockHeight * 2;
  constexpr int tile_width = BlockWidth + 2;
  constexpr int tile_height = output_height + 2;
  __shared__ std::uint8_t tile[tile_height][tile_width];

  const int origin_x = blockIdx.x * BlockWidth;
  const int origin_y = blockIdx.y * output_height;
  const int thread_index = threadIdx.y * BlockWidth + threadIdx.x;
  for (int cell = thread_index; cell < tile_width * tile_height;
       cell += BlockWidth * BlockHeight) {
    const int local_y = cell / tile_width;
    const int local_x = cell - local_y * tile_width;
    tile[local_y][local_x] = PixelOrZero(
        gray, width, height, origin_x + local_x - 1, origin_y + local_y - 1);
  }
  __syncthreads();

  const int x = origin_x + threadIdx.x;
  const int local_x = threadIdx.x + 1;
  const int local_row = threadIdx.y * 2;
  StorePixel<tile_width>(tile, output, width, height, x, origin_y + local_row,
                         local_x, local_row + 1);
  StorePixel<tile_width>(tile, output, width, height, x,
                         origin_y + local_row + 1, local_x, local_row + 2);
}

template <int BlockWidth, int BlockHeight>
void LaunchRows(const std::uint8_t* gray, std::uint8_t* output, int width,
                int height) {
  constexpr int output_height = BlockHeight * 2;
  const dim3 block(BlockWidth, BlockHeight);
  const dim3 grid((width + BlockWidth - 1) / BlockWidth,
                  (height + output_height - 1) / output_height);
  SobelRows<BlockWidth, BlockHeight>
      <<<grid, block>>>(gray, output, width, height);
}

[[noreturn]] void InvalidBlock(int block_x, int block_y) {
  std::fprintf(stderr, "неподдерживаемый размер блока: %dx%d\n", block_x,
               block_y);
  std::exit(2);
}

}  // namespace

void LaunchGrayscale(const std::uint8_t* rgb, std::uint8_t* gray, int width,
                     int height) {
  const dim3 block(32, 8);
  const dim3 grid((width + block.x - 1) / block.x,
                  (height + block.y - 1) / block.y);
  Grayscale<<<grid, block>>>(rgb, gray, width, height);
}

void LaunchSobelGlobal(const std::uint8_t* gray, std::uint8_t* output,
                       int width, int height, int block_x, int block_y) {
  const dim3 block(block_x, block_y);
  const dim3 grid((width + block_x - 1) / block_x,
                  (height + block_y - 1) / block_y);
  SobelGlobal<<<grid, block>>>(gray, output, width, height);
}

void LaunchSobelShared(const std::uint8_t* gray, std::uint8_t* output,
                       int width, int height, int block_x, int block_y) {
  if (block_x == 8 && block_y == 8) {
    LaunchShared<8, 8>(gray, output, width, height);
  } else if (block_x == 16 && block_y == 16) {
    LaunchShared<16, 16>(gray, output, width, height);
  } else if (block_x == 32 && block_y == 8) {
    LaunchShared<32, 8>(gray, output, width, height);
  } else if (block_x == 32 && block_y == 16) {
    LaunchShared<32, 16>(gray, output, width, height);
  } else if (block_x == 32 && block_y == 32) {
    LaunchShared<32, 32>(gray, output, width, height);
  } else {
    InvalidBlock(block_x, block_y);
  }
}

void LaunchSobelRows(const std::uint8_t* gray, std::uint8_t* output, int width,
                     int height, int block_x, int block_y) {
  if (block_x == 8 && block_y == 8) {
    LaunchRows<8, 8>(gray, output, width, height);
  } else if (block_x == 16 && block_y == 16) {
    LaunchRows<16, 16>(gray, output, width, height);
  } else if (block_x == 32 && block_y == 8) {
    LaunchRows<32, 8>(gray, output, width, height);
  } else if (block_x == 32 && block_y == 16) {
    LaunchRows<32, 16>(gray, output, width, height);
  } else if (block_x == 32 && block_y == 32) {
    LaunchRows<32, 32>(gray, output, width, height);
  } else {
    InvalidBlock(block_x, block_y);
  }
}
