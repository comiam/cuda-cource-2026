// Эксперименты вместо профилировщика: понять, куда уходит время в ядрах Собеля.
// Сравниваем на одной картинке (блок 16 x 16):
//   copy        - просто копирует картинку (нижняя граница: один байт на поток,
//                 никакой математики)
//   global      - наше ядро global
//   shared_load - shared-ядро без математики: грузит тайл с рамкой, ждёт на
//                 барьере и записывает центральный пиксель
//   shared      - наше ядро shared
//   shared_opt  - оптимизированное shared: тайл грузится без цикла
// Если global ~ copy, то математика почти ничего не стоит. Если shared_load ~
// shared, то всё время уходит на загрузку тайла и барьер, а не на счёт.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

#include "sobel.h"

namespace {

constexpr int warmup_runs = 3;
constexpr int timed_runs = 20;
constexpr int block_size = 16;
constexpr int tile_size = block_size + 2;

void Check(cudaError_t err) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
    std::exit(1);
  }
}

// Просто копирует пиксель: один поток - один байт.
__global__ void CopyKernel(const unsigned char* input, unsigned char* output,
                           int width, int height) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }
  output[y * width + x] = input[y * width + x];
}

// Загрузка тайла 18 x 18 с рамкой и барьер, как в настоящем shared-ядре, но
// вместо Собеля просто записываем центральный пиксель тайла.
__global__ void SharedLoadKernel(const unsigned char* input,
                                 unsigned char* output, int width, int height) {
  __shared__ unsigned char tile[tile_size][tile_size];

  int x = blockIdx.x * block_size + threadIdx.x;
  int y = blockIdx.y * block_size + threadIdx.y;
  int tile_x0 = blockIdx.x * block_size - 1;
  int tile_y0 = blockIdx.y * block_size - 1;

  int thread_id = threadIdx.y * block_size + threadIdx.x;
  for (int i = thread_id; i < tile_size * tile_size;
       i += block_size * block_size) {
    int tile_row = i / tile_size;
    int tile_col = i % tile_size;
    int source_x = tile_x0 + tile_col;
    int source_y = tile_y0 + tile_row;
    if (source_x >= 0 && source_x < width && source_y >= 0 &&
        source_y < height) {
      tile[tile_row][tile_col] = input[source_y * width + source_x];
    } else {
      tile[tile_row][tile_col] = 0;
    }
  }
  __syncthreads();

  if (x >= width || y >= height) {
    return;
  }
  output[y * width + x] = tile[threadIdx.y + 1][threadIdx.x + 1];
}

// Время одного запуска (мс): launch запускает ядро, мерим cudaEvent.
float TimeLaunch(const std::function<void()>& launch) {
  cudaEvent_t start;
  cudaEvent_t stop;
  Check(cudaEventCreate(&start));
  Check(cudaEventCreate(&stop));
  Check(cudaEventRecord(start));
  launch();
  Check(cudaGetLastError());
  Check(cudaEventRecord(stop));
  Check(cudaEventSynchronize(stop));
  float milliseconds = 0.0f;
  Check(cudaEventElapsedTime(&milliseconds, start, stop));
  Check(cudaEventDestroy(start));
  Check(cudaEventDestroy(stop));
  return milliseconds;
}

// Прогрев, 20 замеров, печать медианы и скорости: считаем, что ядро читает и
// пишет по одному байту на пиксель (2 * width * height байт).
// run делает один запуск и возвращает время в миллисекундах.
void Bench(const char* name, int size, const std::function<float()>& run) {
  for (int i = 0; i < warmup_runs; ++i) {
    run();
  }
  std::vector<float> times;
  for (int i = 0; i < timed_runs; ++i) {
    times.push_back(run());
  }
  std::sort(times.begin(), times.end());
  const double median = times[times.size() / 2];
  const double gigabytes = 2.0 * size * size / 1e9;
  std::printf("%5d  %-12s %.4f ms  %6.1f GB/s\n", size, name, median,
              gigabytes / (median / 1000.0));
}

}  // namespace

int main() {
  for (int size : {2048, 4096}) {
    const size_t bytes = static_cast<size_t>(size) * size;
    std::vector<unsigned char> input(bytes);
    for (size_t i = 0; i < bytes; ++i) {
      input[i] = static_cast<unsigned char>(std::rand() % 256);
    }
    unsigned char* d_input = nullptr;
    unsigned char* d_output = nullptr;
    Check(cudaMalloc(&d_input, bytes));
    Check(cudaMalloc(&d_output, bytes));
    Check(cudaMemcpy(d_input, input.data(), bytes, cudaMemcpyHostToDevice));

    dim3 block(block_size, block_size);
    dim3 grid((size + block_size - 1) / block_size,
              (size + block_size - 1) / block_size);

    Bench("copy", size, [&] {
      return TimeLaunch(
          [&] { CopyKernel<<<grid, block>>>(d_input, d_output, size, size); });
    });
    Bench("global", size, [&] {
      return TimeSobelKernel(d_input, d_output, size, size,
                             SobelVariant::kGlobal, block_size, block_size);
    });
    Bench("shared_load", size, [&] {
      return TimeLaunch([&] {
        SharedLoadKernel<<<grid, block>>>(d_input, d_output, size, size);
      });
    });
    Bench("shared", size, [&] {
      return TimeSobelKernel(d_input, d_output, size, size,
                             SobelVariant::kShared, block_size, block_size);
    });
    Bench("shared_opt", size, [&] {
      return TimeSobelKernel(d_input, d_output, size, size,
                             SobelVariant::kSharedOpt, block_size, block_size);
    });
    std::printf("\n");

    Check(cudaFree(d_input));
    Check(cudaFree(d_output));
  }
  return 0;
}