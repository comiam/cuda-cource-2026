#include <cstddef>

#include "kernels.h"

__global__ void NaiveMatmul(const float* d_a, const float* d_b, float* d_c,
                            MatmulShape shape) {
  const unsigned int tile_row = blockIdx.y + blockIdx.z * gridDim.y;
  const unsigned int row = tile_row * blockDim.y + threadIdx.y;
  const unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= static_cast<unsigned int>(shape.m) ||
      col >= static_cast<unsigned int>(shape.n)) {
    return;
  }

  const std::size_t a_row = static_cast<std::size_t>(row) * shape.k;
  float sum = 0.0f;
  for (int inner = 0; inner < shape.k; ++inner) {
    const std::size_t b_idx = static_cast<std::size_t>(inner) * shape.n + col;
    sum = fmaf(d_a[a_row + inner], d_b[b_idx], sum);
  }
  d_c[static_cast<std::size_t>(row) * shape.n + col] = sum;
}

__global__ void TiledMatmul(const float* d_a, const float* d_b, float* d_c,
                            MatmulShape shape) {
  extern __shared__ float tiles[];
  const unsigned int tile = blockDim.x;
  float* a_tile = tiles;
  float* b_tile = tiles + tile * tile;
  const unsigned int local_col = threadIdx.x;
  const unsigned int local_row = threadIdx.y;

  const unsigned int tile_row = blockIdx.y + blockIdx.z * gridDim.y;
  const unsigned int first_row = tile_row * tile;
  // Лишний блок последнего слоя целиком выходит до первого барьера.
  if (first_row >= static_cast<unsigned int>(shape.m)) {
    return;
  }

  const unsigned int row = first_row + local_row;
  const unsigned int col = blockIdx.x * tile + local_col;
  const bool valid_row = row < static_cast<unsigned int>(shape.m);
  const bool valid_col = col < static_cast<unsigned int>(shape.n);
  const unsigned int k = shape.k;
  float sum = 0.0f;

  for (unsigned int start = 0; start < k; start += tile) {
    const unsigned int a_col = start + local_col;
    const unsigned int b_row = start + local_row;
    const unsigned int idx = local_row * tile + local_col;

    // Потоки за границей тоже загружают тайл и доходят до обоих барьеров.
    a_tile[idx] = valid_row && a_col < k
                      ? d_a[static_cast<std::size_t>(row) * k + a_col]
                      : 0.0f;
    b_tile[idx] = valid_col && b_row < k
                      ? d_b[static_cast<std::size_t>(b_row) * shape.n + col]
                      : 0.0f;
    __syncthreads();

    const unsigned int tile_width = min(tile, k - start);
    for (unsigned int inner = 0; inner < tile_width; ++inner) {
      sum = fmaf(a_tile[local_row * tile + inner],
                 b_tile[inner * tile + local_col], sum);
    }

    // Следующая загрузка ждёт, пока все потоки закончат чтение текущих тайлов.
    __syncthreads();
  }

  if (valid_row && valid_col) {
    d_c[static_cast<std::size_t>(row) * shape.n + col] = sum;
  }
}

__global__ void ReadSharedColumns(float* d_sums, int padding) {
  extern __shared__ float values[];
  const int stride = BANK_WIDTH + padding;
  const int lane = threadIdx.x % BANK_WIDTH;
  const int warp = threadIdx.x / BANK_WIDTH;

  for (int idx = threadIdx.x; idx < BANK_WIDTH * BANK_WIDTH;
       idx += blockDim.x) {
    const int row = idx / BANK_WIDTH;
    const int col = idx % BANK_WIDTH;
    values[row * stride + col] = static_cast<float>(row + col);
  }
  __syncthreads();

  // Квалификатор volatile сохраняет каждое чтение из shared memory в цикле.
  const volatile float* shared_values = values;
  float sum = 0.0f;
  for (int iteration = 0; iteration < BANK_READS; ++iteration) {
    const int row = (lane + iteration) % BANK_WIDTH;
    sum += shared_values[row * stride + warp];
  }
  d_sums[blockIdx.x * blockDim.x + threadIdx.x] = sum;
}
