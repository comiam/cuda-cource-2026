/**
 * @file sobel.cu
 * @brief Grayscale kernel, the Sobel kernels and their launch functions.
 *
 * The file goes bottom up: the 3x3 window and the filter, the ways to load a
 * window row (global memory, shared tile, warp shuffles), the kernels, and last
 * the host functions declared in sobel.h.
 *
 * Every Sobel kernel lets a thread compute several pixels of one column
 * (rows_per_thread). The template parameter keeps the loop unrolled.
 */

#include "sobel.h"

// Standard library and project headers.
#include <cstddef>
#include <cstdint>

#include "cuda_utils.h"
#include "errors.h"

namespace lab3 {
namespace {

constexpr int gray_block_size = 256;
constexpr float max_magnitude = 255.0f;
// Full warp mask and warp width for the lane exchanges of SobelShuffle.
constexpr unsigned full_mask = 0xffffffffu;
constexpr int warp_size = 32;
// SobelShared always runs 32 x 8 threads; its tile adds a 1-pixel halo.
constexpr int tile_block_x = default_block_x;
constexpr int tile_block_y = default_block_y;
constexpr int tile_width = tile_block_x + 2;

// ---------------------------------------------------------------------------
// 3x3 window and the filter
// ---------------------------------------------------------------------------

// Three neighbouring pixels of one row: columns x - 1, x and x + 1.
struct Row {
  int left;
  int center;
  int right;
};

// Offset of pixel (x, y) in a row-major image without row padding.
__device__ __forceinline__ std::size_t PixelIndex(int x, int y, int width) {
  return static_cast<std::size_t>(y) * width + x;
}

// True for pixels whose whole 3x3 window lies inside the image. Images
// narrower or shorter than 3 pixels have none.
__device__ __forceinline__ bool IsInterior(int x, int y, int width,
                                           int height) {
  return x > 0 && y > 0 && x < width - 1 && y < height - 1;
}

// floor(sqrt(gx^2 + gy^2) + 0.5), clamped to 255. gx^2 + gy^2 stays below
// 2^24, so the float conversion is exact and sqrtf is correctly rounded.
__device__ __forceinline__ std::uint8_t Magnitude(int gx, int gy) {
  const float magnitude = sqrtf(static_cast<float>(gx * gx + gy * gy));
  const float rounded = floorf(magnitude + 0.5f);
  return static_cast<std::uint8_t>(fminf(rounded, max_magnitude));
}

// Applies both masks to the 3x3 window made of three consecutive rows. The
// window center (mid.center) has weight 0 in both masks.
__device__ __forceinline__ std::uint8_t Sobel(const Row& top, const Row& mid,
                                              const Row& bottom) {
  const int gx = (top.right + 2 * mid.right + bottom.right) -
                 (top.left + 2 * mid.left + bottom.left);
  const int gy = (bottom.left + 2 * bottom.center + bottom.right) -
                 (top.left + 2 * top.center + top.right);
  return Magnitude(gx, gy);
}

// ---------------------------------------------------------------------------
// Loading window rows: global memory, shared tile, warp shuffles
// ---------------------------------------------------------------------------

// Columns x - 1, x and x + 1 of image row y, with both coordinates clamped
// to the image, so border pixels never read outside it. Their output is 0
// whatever they read.
__device__ __forceinline__ Row LoadClampedRow(const std::uint8_t* gray,
                                              int width, int height, int x,
                                              int y) {
  const int clamped_y = min(max(y, 0), height - 1);
  const std::uint8_t* row = gray + PixelIndex(0, clamped_y, width);
  return {row[max(x - 1, 0)], row[x], row[min(x + 1, width - 1)]};
}

// Row of the window for one lane of a warp: one global load for the center
// pixel, the horizontal neighbours arrive from the neighbouring lanes with
// shuffles. blockDim.x is a multiple of 32, so the lanes of a warp hold one
// run of consecutive x and the exchange gives the real neighbours. Lane 0 has
// no left lane and lane 31 no right one, they load their extreme pixels from
// global memory instead. Threads outside the image read clamped coordinates
// and join the exchange; their result is discarded by the kernel.
__device__ __forceinline__ Row ShuffleRow(const std::uint8_t* __restrict__ gray,
                                          int width, int height, int x, int y,
                                          int lane) {
  const int clamped_x = min(max(x, 0), width - 1);
  const int clamped_y = min(max(y, 0), height - 1);
  const int center = gray[PixelIndex(clamped_x, clamped_y, width)];
  const int left = __shfl_up_sync(full_mask, center, 1);
  const int right = __shfl_down_sync(full_mask, center, 1);
  if (lane == 0) {
    return {gray[PixelIndex(min(max(x - 1, 0), width - 1), clamped_y, width)],
            center, right};
  }
  if (lane == warp_size - 1) {
    return {left, center,
            gray[PixelIndex(min(x + 1, width - 1), clamped_y, width)]};
  }
  return {left, center, right};
}

// Columns x - 1, x and x + 1 of a tile row. The caller keeps them in bounds.
__device__ __forceinline__ Row LoadRow(const std::uint8_t* row, int x) {
  return {row[x - 1], row[x], row[x + 1]};
}

// Loads the block's tile from global memory: tile[r][c] is image pixel
// (x0 - 1 + c, y0 - 1 + r), where (x0, y0) is the block's first output pixel.
// Cells outside the image get 0: they only feed border pixels, which are
// zeroed anyway.
//
// Body, columns 1..32: warp w loads tile rows w, w + 8, w + 16, ..., so each
// load reads 32 consecutive bytes of one image row with all 32 lanes active.
// Halo columns 0 and 33: thread t < 2 * tile_height loads one cell; these
// reads are scattered over rows, but there are only two per tile row.
template <int rows>
__device__ __forceinline__ void LoadTile(const std::uint8_t* gray, int width,
                                         int height,
                                         std::uint8_t (*tile)[tile_width]) {
  constexpr int tile_height = tile_block_y * rows + 2;
  static_assert(2 * tile_height <= tile_block_x * tile_block_y,
                "one pass must cover both halo columns");
  const int x0 = blockIdx.x * tile_block_x;
  const int y0 = blockIdx.y * tile_block_y * rows;

  const int x = x0 + threadIdx.x;
  for (int r = threadIdx.y; r < tile_height; r += tile_block_y) {
    const int y = y0 - 1 + r;
    const bool inside = x < width && y >= 0 && y < height;
    tile[r][threadIdx.x + 1] =
        inside ? gray[static_cast<std::size_t>(y) * width + x] : 0;
  }

  const int t = threadIdx.y * tile_block_x + threadIdx.x;
  if (t < 2 * tile_height) {
    const int r = t % tile_height;
    const int c = t < tile_height ? 0 : tile_width - 1;
    const int hx = x0 - 1 + c;
    const int hy = y0 - 1 + r;
    const bool inside = hx >= 0 && hx < width && hy >= 0 && hy < height;
    tile[r][c] = inside ? gray[static_cast<std::size_t>(hy) * width + hx] : 0;
  }
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

__global__ void GrayscaleKernel(const std::uint8_t* __restrict__ rgb,
                                std::uint8_t* __restrict__ gray,
                                std::size_t pixel_count) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= pixel_count) {
    return;
  }
  const unsigned r = rgb[3 * i];
  const unsigned g = rgb[3 * i + 1];
  const unsigned b = rgb[3 * i + 2];
  const unsigned luma = (299 * r + 587 * g + 114 * b + 500) / 1000;
  gray[i] = static_cast<std::uint8_t>(luma);
}

// Each thread computes `rows` pixels of one column, top to bottom. The 3x3
// window slides down in registers, so each next pixel needs one new row
// (3 loads) instead of 8 loads. rows = 1 is the plain one-pixel kernel.
template <int rows>
__global__ void SobelGlobal(const std::uint8_t* __restrict__ gray,
                            std::uint8_t* __restrict__ edges, int width,
                            int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int first_y = (blockIdx.y * blockDim.y + threadIdx.y) * rows;
  if (x >= width || first_y >= height) {
    return;
  }
  Row top = LoadClampedRow(gray, width, height, x, first_y - 1);
  Row mid = LoadClampedRow(gray, width, height, x, first_y);
  // nvcc does not unroll this loop for rows = 8 on its own (measured).
#pragma unroll
  for (int i = 0; i < rows; ++i) {
    const int y = first_y + i;
    if (y >= height) {
      return;
    }
    const Row bottom = LoadClampedRow(gray, width, height, x, y + 1);
    const bool inside = IsInterior(x, y, width, height);
    edges[PixelIndex(x, y, width)] = inside ? Sobel(top, mid, bottom) : 0;
    top = mid;
    mid = bottom;
  }
}

// A 32 x 8 block owns 32 x (8 * rows) output pixels. It loads them into a
// static shared tile together with a 1-pixel halo, corners included, then
// each thread slides its window down `rows` tile rows, as in SobelGlobal.
// The block shape is fixed at compile time.
template <int rows>
__global__ void __launch_bounds__(tile_block_x* tile_block_y)
    SobelShared(const std::uint8_t* __restrict__ gray,
                std::uint8_t* __restrict__ edges, int width, int height) {
  __shared__ std::uint8_t tile[tile_block_y * rows + 2][tile_width];
  LoadTile<rows>(gray, width, height, tile);
  // Every thread must reach the barrier, including those outside the image.
  __syncthreads();

  const int tx = threadIdx.x + 1;  // tile column of this thread's pixels
  const int first_ty = threadIdx.y * rows + 1;
  const int x = blockIdx.x * tile_block_x + threadIdx.x;
  const int first_y = blockIdx.y * tile_block_y * rows + threadIdx.y * rows;
  if (x >= width) {
    return;
  }
  Row top = LoadRow(tile[first_ty - 1], tx);
  Row mid = LoadRow(tile[first_ty], tx);
#pragma unroll
  for (int i = 0; i < rows; ++i) {
    const int y = first_y + i;
    if (y >= height) {
      return;
    }
    const Row bottom = LoadRow(tile[first_ty + i + 1], tx);
    const bool inside = IsInterior(x, y, width, height);
    edges[PixelIndex(x, y, width)] = inside ? Sobel(top, mid, bottom) : 0;
    top = mid;
    mid = bottom;
  }
}

// Same register window as SobelGlobal, but each new row costs one global
// load per thread: the horizontal neighbours of the window come from the
// neighbouring lanes of the warp (SobelShuffle needs blockDim.x % 32 == 0).
// No thread returns before the last shuffle: threads outside the image keep
// reading clamped pixels and exchanging them, and skip only the write.
template <int rows>
__global__ void SobelShuffle(const std::uint8_t* __restrict__ gray,
                             std::uint8_t* __restrict__ edges, int width,
                             int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int first_y = (blockIdx.y * blockDim.y + threadIdx.y) * rows;
  const int lane = threadIdx.x % warp_size;
  Row top = ShuffleRow(gray, width, height, x, first_y - 1, lane);
  Row mid = ShuffleRow(gray, width, height, x, first_y, lane);
#pragma unroll
  for (int i = 0; i < rows; ++i) {
    const int y = first_y + i;
    const Row bottom = ShuffleRow(gray, width, height, x, y + 1, lane);
    if (x < width && y < height) {
      const bool inside = IsInterior(x, y, width, height);
      edges[PixelIndex(x, y, width)] = inside ? Sobel(top, mid, bottom) : 0;
    }
    top = mid;
    mid = bottom;
  }
}

// ---------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------

template <int rows>
void LaunchSobelRows(Mode mode, const std::uint8_t* d_gray,
                     std::uint8_t* d_edges, int width, int height, dim3 block) {
  const unsigned block_rows = block.y * rows;
  const dim3 grid((width + block.x - 1) / block.x,
                  (height + block_rows - 1) / block_rows);
  switch (mode) {
    case Mode::Global:
      SobelGlobal<rows><<<grid, block>>>(d_gray, d_edges, width, height);
      break;
    case Mode::Shared:
      SobelShared<rows><<<grid, block>>>(d_gray, d_edges, width, height);
      break;
    case Mode::Shuffle:
      SobelShuffle<rows><<<grid, block>>>(d_gray, d_edges, width, height);
      break;
  }
}

}  // namespace

const char* ModeName(Mode mode) {
  switch (mode) {
    case Mode::Global:
      return "global";
    case Mode::Shared:
      return "shared";
    case Mode::Shuffle:
      return "shuffle";
  }
  return "unknown";
}

bool IsSupportedRows(int rows_per_thread) {
  return rows_per_thread == 1 || rows_per_thread == 2 || rows_per_thread == 4 ||
         rows_per_thread == 8;
}

void LaunchGrayscale(const std::uint8_t* d_rgb, std::uint8_t* d_gray, int width,
                     int height) {
  const std::size_t pixel_count = static_cast<std::size_t>(width) * height;
  const auto blocks = static_cast<unsigned>(
      (pixel_count + gray_block_size - 1) / gray_block_size);
  GrayscaleKernel<<<blocks, gray_block_size>>>(d_rgb, d_gray, pixel_count);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchSobel(Mode mode, const std::uint8_t* d_gray, std::uint8_t* d_edges,
                 int width, int height, dim3 block, int rows_per_thread) {
  if (mode == Mode::Shuffle && block.x % warp_size != 0) {
    throw RuntimeFailure("shuffle mode needs a block with x % 32 == 0");
  }
  if (mode == Mode::Shared &&
      (block.x != tile_block_x || block.y != tile_block_y)) {
    throw RuntimeFailure("shared mode needs a 32x8 block");
  }
  switch (rows_per_thread) {
    case 1:
      LaunchSobelRows<1>(mode, d_gray, d_edges, width, height, block);
      break;
    case 2:
      LaunchSobelRows<2>(mode, d_gray, d_edges, width, height, block);
      break;
    case 4:
      LaunchSobelRows<4>(mode, d_gray, d_edges, width, height, block);
      break;
    case 8:
      LaunchSobelRows<8>(mode, d_gray, d_edges, width, height, block);
      break;
    default:
      throw RuntimeFailure("unsupported rows_per_thread");
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace lab3
