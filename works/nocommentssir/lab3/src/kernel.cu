#include "kernel.cuh"

void Check(cudaError_t status) {
  if (status == cudaSuccess) {
    return;
  }
  std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
  std::exit(EXIT_FAILURE);
}

__device__ unsigned char LoadPixel(const unsigned char *input, int x, int y,
                                   int width, int height) {
  if (x < 0 || x >= width || y < 0 || y >= height) {
    return 0;
  }
  return input[y * width + x];
}

__device__ unsigned char CalcSobelValue(int x0y0, int x1y0, int x2y0, int x0y1,
                                        int x2y1, int x0y2, int x1y2,
                                        int x2y2) {
  int g_x = -x0y0 + x2y0 - 2 * x0y1 + 2 * x2y1 - x0y2 + x2y2;
  int g_y = -x0y0 - 2 * x1y0 - x2y0 + x0y2 + 2 * x1y2 + x2y2;
  float res = sqrtf(g_x * g_x + g_y * g_y);
  int value = static_cast<int>(floorf(res + 0.5f));

  if (value > 255) {
    value = 255;
  }

  return static_cast<unsigned char>(value);
}

__global__ void SobelGlobal(unsigned char *img, unsigned char *out, int width,
                            int height) {
  size_t x = blockIdx.x * blockDim.x + threadIdx.x;
  size_t y = blockIdx.y * blockDim.y + threadIdx.y;

  if (x >= width || y >= height) {
    return;
  }

  if (x == 0 || x == width - 1 || y == 0 || y == height - 1) {
    out[y * width + x] = 0;
    return;
  }

  out[y * width + x] =
      CalcSobelValue(img[(y - 1) * width + (x - 1)], img[(y - 1) * width + x],
                     img[(y - 1) * width + (x + 1)], img[y * width + (x - 1)],
                     img[y * width + (x + 1)], img[(y + 1) * width + (x - 1)],
                     img[(y + 1) * width + x], img[(y + 1) * width + (x + 1)]);
}

__device__ void LoadSharedTile(const unsigned char *img, unsigned char *tile,
                               int width, int height) {
  int tx = threadIdx.x;
  int ty = threadIdx.y;
  int x = blockIdx.x * blockDim.x + tx;
  int y = blockIdx.y * blockDim.y + ty;
  int tile_width = blockDim.x + 2;
  int idx = (ty + 1) * tile_width + (tx + 1);

  tile[idx] = LoadPixel(img, x, y, width, height);

  if (tx == 0) {
    tile[idx - 1] = LoadPixel(img, x - 1, y, width, height);
  }
  if (tx == blockDim.x - 1) {
    tile[idx + 1] = LoadPixel(img, x + 1, y, width, height);
  }
  if (ty == 0) {
    tile[idx - tile_width] = LoadPixel(img, x, y - 1, width, height);
  }
  if (ty == blockDim.y - 1) {
    tile[idx + tile_width] = LoadPixel(img, x, y + 1, width, height);
  }
  if (tx == 0 && ty == 0) {
    tile[idx - 1 - tile_width] = LoadPixel(img, x - 1, y - 1, width, height);
  }
  if (tx == blockDim.x - 1 && ty == 0) {
    tile[idx + 1 - tile_width] = LoadPixel(img, x + 1, y - 1, width, height);
  }
  if (tx == 0 && ty == blockDim.y - 1) {
    tile[idx - 1 + tile_width] = LoadPixel(img, x - 1, y + 1, width, height);
  }
  if (tx == blockDim.x - 1 && ty == blockDim.y - 1) {
    tile[idx + 1 + tile_width] = LoadPixel(img, x + 1, y + 1, width, height);
  }
}

__global__ void SobelShared(unsigned char *img, unsigned char *out, int width,
                            int height) {
  extern __shared__ unsigned char tile[];

  int sx = threadIdx.x + 1;
  int sy = threadIdx.y + 1;
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  int tile_width = blockDim.x + 2;
  int global_idx = y * width + x;

  LoadSharedTile(img, tile, width, height);
  __syncthreads();

  if (x >= width || y >= height) {
    return;
  }

  if (x == 0 || x == width - 1 || y == 0 || y == height - 1) {
    out[global_idx] = 0;
    return;
  }

  out[global_idx] = CalcSobelValue(
      tile[(sy - 1) * tile_width + (sx - 1)], tile[(sy - 1) * tile_width + sx],
      tile[(sy - 1) * tile_width + (sx + 1)], tile[sy * tile_width + (sx - 1)],
      tile[sy * tile_width + (sx + 1)], tile[(sy + 1) * tile_width + (sx - 1)],
      tile[(sy + 1) * tile_width + sx], tile[(sy + 1) * tile_width + (sx + 1)]);
}

template <int BX, int BY>
__device__ __forceinline__ void LoadOptimizedTile(const unsigned char *img,
                                                  unsigned char *tile,
                                                  int width, int height) {
  constexpr int tile_width = BX + 2;
  constexpr int tile_height = 2 * BY + 2;
  constexpr int threads = BX * BY;
  constexpr int cols = BX / 4;

  static_assert(BX % 4 == 0);

  const int tid = threadIdx.y * BX + threadIdx.x;
  const int base_x = blockIdx.x * BX;
  const int base_y = blockIdx.y * 2 * BY;

  for (int i = tid; i < tile_height * cols; i += threads) {
    const int row = i / cols;
    const int col = (i % cols) * 4;

    const int x = base_x + col;
    const int y = base_y + row - 1;
    const int dst = row * tile_width + col + 1;

    if (y >= 0 && y < height && x >= 0 && x + 3 < width &&
        (static_cast<size_t>(y) * width + x) % 4 == 0) {
      const uchar4 pixels = *reinterpret_cast<const uchar4 *>(
          img + static_cast<size_t>(y) * width + x);

      tile[dst] = pixels.x;
      tile[dst + 1] = pixels.y;
      tile[dst + 2] = pixels.z;
      tile[dst + 3] = pixels.w;
    } else {
      for (int k = 0; k < 4; ++k) {
        tile[dst + k] = LoadPixel(img, x + k, y, width, height);
      }
    }
  }

  for (int row = tid; row < tile_height; row += threads) {
    const int y = base_y + row - 1;

    tile[row * tile_width] = LoadPixel(img, base_x - 1, y, width, height);

    tile[row * tile_width + tile_width - 1] =
        LoadPixel(img, base_x + BX, y, width, height);
  }
}

template <int BX, int BY>
__global__ void SobelSharedOptimized(unsigned char *img, unsigned char *out,
                                     int width, int height) {
  extern __shared__ unsigned char tile[];
  constexpr int tile_width = BX + 2;

  int sx = threadIdx.x + 1;
  int sy = 2 * threadIdx.y + 1;
  int g_x = blockIdx.x * BX + threadIdx.x;
  int g_y = blockIdx.y * 2 * BY + 2 * threadIdx.y;
  int global_idx = g_y * width + g_x;

  LoadOptimizedTile<BX, BY>(img, tile, width, height);
  __syncthreads();

  if (g_x >= width || g_y >= height) {
    return;
  }

  int p00 = tile[(sy - 1) * tile_width + (sx - 1)];
  int p01 = tile[(sy - 1) * tile_width + sx];
  int p02 = tile[(sy - 1) * tile_width + (sx + 1)];
  int p10 = tile[sy * tile_width + (sx - 1)];
  int p11 = tile[sy * tile_width + sx];
  int p12 = tile[sy * tile_width + (sx + 1)];
  int p20 = tile[(sy + 1) * tile_width + (sx - 1)];
  int p21 = tile[(sy + 1) * tile_width + sx];
  int p22 = tile[(sy + 1) * tile_width + (sx + 1)];
  int p30 = tile[(sy + 2) * tile_width + (sx - 1)];
  int p31 = tile[(sy + 2) * tile_width + sx];
  int p32 = tile[(sy + 2) * tile_width + (sx + 1)];

  if (g_x == 0 || g_x == width - 1 || g_y == 0 || g_y == height - 1) {
    out[global_idx] = 0;
  } else {
    out[global_idx] = CalcSobelValue(p00, p01, p02, p10, p12, p20, p21, p22);
  }

  if (g_y + 1 < height) {
    if (g_x == 0 || g_x == width - 1 || g_y + 1 == height - 1) {
      out[global_idx + width] = 0;
    } else {
      out[global_idx + width] =
          CalcSobelValue(p10, p11, p12, p20, p22, p30, p31, p32);
    }
  }
}

template __global__ void SobelSharedOptimized<16, 16>(unsigned char *,
                                                      unsigned char *,
                                                      int width, int height);
template __global__ void SobelSharedOptimized<32, 8>(unsigned char *,
                                                     unsigned char *, int width,
                                                     int height);
template __global__ void SobelSharedOptimized<32, 32>(unsigned char *,
                                                      unsigned char *,
                                                      int width, int height);
