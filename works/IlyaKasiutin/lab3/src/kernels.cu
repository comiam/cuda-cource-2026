#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "kernels.h"

namespace {

__device__ std::size_t RowIndex(int row, int col, int width) {
  return static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
         static_cast<std::size_t>(col);
}

__device__ std::uint8_t SobelWindow(int m00, int m01, int m02, int m10, int m12,
                                    int m20, int m21, int m22) {
  const int gx = -m00 + m02 - 2 * m10 + 2 * m12 - m20 + m22;
  const int gy = -m00 - 2 * m01 - m02 + m20 + 2 * m21 + m22;
  const float sum = static_cast<float>(gx * gx + gy * gy);
  const int rounded = static_cast<int>(floorf(sqrtf(sum) + 0.5f));
  return static_cast<std::uint8_t>(rounded > 255 ? 255 : rounded);
}

__device__ std::uint8_t PixelOrZero(const std::uint8_t* gray, int width,
                                    int height, int x, int y) {
  if (static_cast<unsigned>(x) >= static_cast<unsigned>(width) ||
      static_cast<unsigned>(y) >= static_cast<unsigned>(height)) {
    return 0;
  }
  return gray[RowIndex(y, x, width)];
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
  const int value =
      (299 * pixel[0] + 587 * pixel[1] + 114 * pixel[2] + 500) / 1000;
  gray[index] = static_cast<std::uint8_t>(value);
}

__global__ void SobelGlobal(const std::uint8_t* gray, std::uint8_t* edges,
                            int width, int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }
  const std::size_t index = RowIndex(y, x, width);
  if (x == 0 || y == 0 || x + 1 == width || y + 1 == height) {
    edges[index] = 0;
    return;
  }
  const std::uint8_t* mid = gray + index;
  const int row = width;
  edges[index] = SobelWindow(mid[-row - 1], mid[-row], mid[-row + 1], mid[-1],
                             mid[1], mid[row - 1], mid[row], mid[row + 1]);
}

template <int BX, int BY>
__global__ void SobelShared(const std::uint8_t* gray, std::uint8_t* edges,
                            int width, int height) {
  constexpr int tile_width = BX + 2;
  constexpr int tile_height = BY + 2;
  __shared__ std::uint8_t tile[tile_height][tile_width];

  const int origin_x = blockIdx.x * BX;
  const int origin_y = blockIdx.y * BY;
  const int tid = threadIdx.y * BX + threadIdx.x;
  const int threads = BX * BY;
  for (int cell = tid; cell < tile_width * tile_height; cell += threads) {
    const int local_y = cell / tile_width;
    const int local_x = cell - local_y * tile_width;
    tile[local_y][local_x] = PixelOrZero(
        gray, width, height, origin_x + local_x - 1, origin_y + local_y - 1);
  }
  __syncthreads();

  const int x = origin_x + threadIdx.x;
  const int y = origin_y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }
  const std::size_t index = RowIndex(y, x, width);
  if (x == 0 || y == 0 || x + 1 == width || y + 1 == height) {
    edges[index] = 0;
    return;
  }
  const int ly = threadIdx.y + 1;
  const int lx = threadIdx.x + 1;
  edges[index] =
      SobelWindow(tile[ly - 1][lx - 1], tile[ly - 1][lx], tile[ly - 1][lx + 1],
                  tile[ly][lx - 1], tile[ly][lx + 1], tile[ly + 1][lx - 1],
                  tile[ly + 1][lx], tile[ly + 1][lx + 1]);
}

template <int BX, int BY>
void LaunchShared(const std::uint8_t* gray, std::uint8_t* edges, int width,
                  int height) {
  const dim3 block(BX, BY);
  const dim3 grid((width + BX - 1) / BX, (height + BY - 1) / BY);
  SobelShared<BX, BY><<<grid, block>>>(gray, edges, width, height);
}

template <int TW>
__device__ __forceinline__ void StorePixel(const std::uint8_t tile[][TW],
                                           std::uint8_t* edges, int width,
                                           int height, int x, int y, int lx,
                                           int ly) {
  if (x >= width || y >= height) {
    return;
  }
  const std::size_t index = RowIndex(y, x, width);
  if (x == 0 || y == 0 || x + 1 == width || y + 1 == height) {
    edges[index] = 0;
    return;
  }
  edges[index] =
      SobelWindow(tile[ly - 1][lx - 1], tile[ly - 1][lx], tile[ly - 1][lx + 1],
                  tile[ly][lx - 1], tile[ly][lx + 1], tile[ly + 1][lx - 1],
                  tile[ly + 1][lx], tile[ly + 1][lx + 1]);
}

template <int BX, int BY>
__global__ void SobelRows(const std::uint8_t* gray, std::uint8_t* edges,
                          int width, int height) {
  constexpr int out_height = BY * 2;
  constexpr int tile_width = BX + 2;
  constexpr int tile_height = out_height + 2;
  __shared__ std::uint8_t tile[tile_height][tile_width];

  const int origin_x = blockIdx.x * BX;
  const int origin_y = blockIdx.y * out_height;
  const int tid = threadIdx.y * BX + threadIdx.x;
  for (int cell = tid; cell < tile_width * tile_height; cell += BX * BY) {
    const int local_y = cell / tile_width;
    const int local_x = cell - local_y * tile_width;
    tile[local_y][local_x] = PixelOrZero(
        gray, width, height, origin_x + local_x - 1, origin_y + local_y - 1);
  }
  __syncthreads();

  const int x = origin_x + threadIdx.x;
  const int lx = threadIdx.x + 1;
  const int local_row = threadIdx.y * 2;
  StorePixel<tile_width>(tile, edges, width, height, x, origin_y + local_row,
                         lx, local_row + 1);
  StorePixel<tile_width>(tile, edges, width, height, x,
                         origin_y + local_row + 1, lx, local_row + 2);
}

template <int BX, int BY>
void LaunchRows(const std::uint8_t* gray, std::uint8_t* edges, int width,
                int height) {
  constexpr int out_height = BY * 2;
  const dim3 block(BX, BY);
  const dim3 grid((width + BX - 1) / BX,
                  (height + out_height - 1) / out_height);
  SobelRows<BX, BY><<<grid, block>>>(gray, edges, width, height);
}

}  // namespace

void LaunchGrayscale(const std::uint8_t* rgb, std::uint8_t* gray, int width,
                     int height) {
  const dim3 block(32, 8);
  const dim3 grid((width + block.x - 1) / block.x,
                  (height + block.y - 1) / block.y);
  Grayscale<<<grid, block>>>(rgb, gray, width, height);
}

void LaunchSobelGlobal(const std::uint8_t* gray, std::uint8_t* edges, int width,
                       int height, int block_x, int block_y) {
  const dim3 block(block_x, block_y);
  const dim3 grid((width + block_x - 1) / block_x,
                  (height + block_y - 1) / block_y);
  SobelGlobal<<<grid, block>>>(gray, edges, width, height);
}

void LaunchSobelShared(const std::uint8_t* gray, std::uint8_t* edges, int width,
                       int height, int block_x, int block_y) {
  if (block_x == 8 && block_y == 8) {
    LaunchShared<8, 8>(gray, edges, width, height);
  } else if (block_x == 16 && block_y == 16) {
    LaunchShared<16, 16>(gray, edges, width, height);
  } else if (block_x == 32 && block_y == 8) {
    LaunchShared<32, 8>(gray, edges, width, height);
  } else {
    LaunchShared<32, 16>(gray, edges, width, height);
  }
}

void LaunchSobelRows(const std::uint8_t* gray, std::uint8_t* edges, int width,
                     int height, int block_x, int block_y) {
  if (block_x == 8 && block_y == 8) {
    LaunchRows<8, 8>(gray, edges, width, height);
  } else if (block_x == 16 && block_y == 16) {
    LaunchRows<16, 16>(gray, edges, width, height);
  } else if (block_x == 32 && block_y == 8) {
    LaunchRows<32, 8>(gray, edges, width, height);
  } else {
    LaunchRows<32, 16>(gray, edges, width, height);
  }
}
