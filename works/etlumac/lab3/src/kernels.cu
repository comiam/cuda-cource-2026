#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "sobel.h"

namespace {

// Размер блока по умолчанию: 16 x 16 (его использует SobelOnGpu).
constexpr int default_block = 16;

// Проверка кода ошибки CUDA: при ошибке печатаем сообщение и выходим с кодом 1.
void Check(cudaError_t err) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
    std::exit(1);
  }
}

// Считает выходной пиксель по 8 соседям (центральный пиксель умножается на 0).
// Её используют все ядра: они отличаются только тем, откуда берут пиксели.
__device__ unsigned char SobelValue(int top_left, int top, int top_right,
                                    int left, int right, int bottom_left,
                                    int bottom, int bottom_right) {
  // Маски Собеля.
  int gx =
      -top_left + top_right - 2 * left + 2 * right - bottom_left + bottom_right;
  int gy =
      -top_left - 2 * top - top_right + bottom_left + 2 * bottom + bottom_right;

  // Модуль градиента: округляем до ближайшего целого и ограничиваем сверху 255.
  float magnitude = sqrtf(static_cast<float>(gx * gx + gy * gy));
  int value = static_cast<int>(floorf(magnitude + 0.5f));
  if (value > 255) {
    value = 255;
  }
  return static_cast<unsigned char>(value);
}

// Читает пиксель (x, y) из глобальной памяти. Для координат за границей
// картинки возвращает 0.
__device__ unsigned char LoadPixel(const unsigned char* input, int x, int y,
                                   int width, int height) {
  if (x < 0 || x >= width || y < 0 || y >= height) {
    return 0;
  }
  return input[y * width + x];
}

// Ядро global: один поток считает один выходной пиксель (x, y).
// Все 9 пикселей окрестности читаются прямо из глобальной памяти.
__global__ void SobelGlobalKernel(const unsigned char* input,
                                  unsigned char* output, int width,
                                  int height) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }

  // На внешней рамке результат равен нулю.
  if (x == 0 || y == 0 || x == width - 1 || y == height - 1) {
    output[y * width + x] = 0;
    return;
  }

  output[y * width + x] =
      SobelValue(input[(y - 1) * width + (x - 1)], input[(y - 1) * width + x],
                 input[(y - 1) * width + (x + 1)], input[y * width + (x - 1)],
                 input[y * width + (x + 1)], input[(y + 1) * width + (x - 1)],
                 input[(y + 1) * width + x], input[(y + 1) * width + (x + 1)]);
}

// Ядро shared: блок kBlockX x kBlockY сначала вместе загружает в shared memory
// кусок картинки (свои пиксели и рамку в 1 пиксель вокруг), потом каждый поток
// считает свой пиксель из этого тайла. Для блока 16 x 16 тайл 18 x 18.
template <int kBlockX, int kBlockY>
__global__ void SobelSharedKernel(const unsigned char* input,
                                  unsigned char* output, int width,
                                  int height) {
  constexpr int tile_width = kBlockX + 2;
  constexpr int tile_height = kBlockY + 2;
  __shared__ unsigned char tile[tile_height][tile_width];

  int x = blockIdx.x * kBlockX + threadIdx.x;
  int y = blockIdx.y * kBlockY + threadIdx.y;

  // Координаты в картинке левого верхнего угла тайла (с учётом рамки).
  int tile_x0 = blockIdx.x * kBlockX - 1;
  int tile_y0 = blockIdx.y * kBlockY - 1;

  // Загрузка: клеток в тайле больше, чем потоков в блоке. Поток берёт клетку
  // со своим номером, потом ещё одну через kBlockX * kBlockY и так далее, пока
  // клетки не кончатся. Клетки за границей картинки заполняем нулями.
  int thread_id = threadIdx.y * kBlockX + threadIdx.x;
  for (int i = thread_id; i < tile_width * tile_height;
       i += kBlockX * kBlockY) {
    int tile_row = i / tile_width;
    int tile_col = i % tile_width;
    int source_x = tile_x0 + tile_col;
    int source_y = tile_y0 + tile_row;
    if (source_x >= 0 && source_x < width && source_y >= 0 &&
        source_y < height) {
      tile[tile_row][tile_col] = input[source_y * width + source_x];
    } else {
      tile[tile_row][tile_col] = 0;
    }
  }

  // Все потоки блока (в том числе те, у кого нет выходного пикселя) доходят до
  // барьера: после него весь тайл готов к чтению.
  __syncthreads();

  if (x >= width || y >= height) {
    return;
  }

  // На внешней рамке результат равен нулю.
  if (x == 0 || y == 0 || x == width - 1 || y == height - 1) {
    output[y * width + x] = 0;
    return;
  }

  // Положение пикселя (x, y) внутри тайла: сдвиг на 1 из-за рамки.
  int row = threadIdx.y + 1;
  int col = threadIdx.x + 1;
  output[y * width + x] = SobelValue(
      tile[row - 1][col - 1], tile[row - 1][col], tile[row - 1][col + 1],
      tile[row][col - 1], tile[row][col + 1], tile[row + 1][col - 1],
      tile[row + 1][col], tile[row + 1][col + 1]);
}

// Вспомогательная функция для SobelSharedOptKernel: кладёт в тайл рамку
// (верхнюю/нижнюю строки, левый/правый столбцы) и четыре угла вокруг пикселя
// потока. Вынесена отдельно, чтобы само ядро оставалось коротким — логика и
// результат те же, что были внутри ядра.
template <int kBlockX, int kBlockY>
__device__ __forceinline__ void LoadHalo(
    const unsigned char* input, int x, int y, int width, int height, int row,
    int col, bool first_row, bool last_row, bool first_col, bool last_col,
    unsigned char tile[kBlockY + 2][kBlockX + 2]) {
  // Рамка: верхняя и нижняя строки, левый и правый столбцы.
  if (first_row) {
    tile[0][col] = LoadPixel(input, x, y - 1, width, height);
  }
  if (last_row) {
    tile[kBlockY + 1][col] = LoadPixel(input, x, y + 1, width, height);
  }
  if (first_col) {
    tile[row][0] = LoadPixel(input, x - 1, y, width, height);
  }
  if (last_col) {
    tile[row][kBlockX + 1] = LoadPixel(input, x + 1, y, width, height);
  }

  // Углы рамки.
  if (first_row && first_col) {
    tile[0][0] = LoadPixel(input, x - 1, y - 1, width, height);
  }
  if (first_row && last_col) {
    tile[0][kBlockX + 1] = LoadPixel(input, x + 1, y - 1, width, height);
  }
  if (last_row && first_col) {
    tile[kBlockY + 1][0] = LoadPixel(input, x - 1, y + 1, width, height);
  }
  if (last_row && last_col) {
    tile[kBlockY + 1][kBlockX + 1] =
        LoadPixel(input, x + 1, y + 1, width, height);
  }
}

// Ядро shared_opt: тот же тайл с рамкой, но загрузка без цикла с делением и
// остатком (они дают много лишних инструкций). Каждый поток кладёт в тайл свой
// пиксель, потоки у края блока дополнительно кладут соседние клетки рамки
// (и углы — это делает LoadHalo). Клетки за границей картинки получают 0.
template <int kBlockX, int kBlockY>
__global__ void SobelSharedOptKernel(const unsigned char* input,
                                     unsigned char* output, int width,
                                     int height) {
  __shared__ unsigned char tile[kBlockY + 2][kBlockX + 2];

  int x = blockIdx.x * kBlockX + threadIdx.x;
  int y = blockIdx.y * kBlockY + threadIdx.y;

  // Положение пикселя (x, y) внутри тайла: сдвиг на 1 из-за рамки.
  int row = threadIdx.y + 1;
  int col = threadIdx.x + 1;

  bool first_row = threadIdx.y == 0;
  bool last_row = threadIdx.y == kBlockY - 1;
  bool first_col = threadIdx.x == 0;
  bool last_col = threadIdx.x == kBlockX - 1;

  // Свой пиксель.
  tile[row][col] = LoadPixel(input, x, y, width, height);

  // Рамка и углы вокруг своего пикселя (если поток у края блока).
  LoadHalo<kBlockX, kBlockY>(input, x, y, width, height, row, col, first_row,
                             last_row, first_col, last_col, tile);

  // Все потоки блока (в том числе те, у кого нет выходного пикселя) доходят до
  // барьера: после него весь тайл готов к чтению.
  __syncthreads();

  if (x >= width || y >= height) {
    return;
  }

  // На внешней рамке результат равен нулю.
  if (x == 0 || y == 0 || x == width - 1 || y == height - 1) {
    output[y * width + x] = 0;
    return;
  }

  output[y * width + x] = SobelValue(
      tile[row - 1][col - 1], tile[row - 1][col], tile[row - 1][col + 1],
      tile[row][col - 1], tile[row][col + 1], tile[row + 1][col - 1],
      tile[row + 1][col], tile[row + 1][col + 1]);
}

// Запускает shared-ядро (обычное или оптимизированное) с блоком
// kBlockX x kBlockY.
template <int kBlockX, int kBlockY>
void LaunchShared(bool optimized, dim3 grid, const unsigned char* d_input,
                  unsigned char* d_output, int width, int height) {
  dim3 block(kBlockX, kBlockY);
  if (optimized) {
    SobelSharedOptKernel<kBlockX, kBlockY>
        <<<grid, block>>>(d_input, d_output, width, height);
  } else {
    SobelSharedKernel<kBlockX, kBlockY>
        <<<grid, block>>>(d_input, d_output, width, height);
  }
}

// Запускает нужное ядро с блоком block_x x block_y. Блоков по каждой оси
// столько, чтобы покрыть всю картинку. Размер блока shared-ядра - параметр
// шаблона, поэтому поддерживаемые размеры перечислены здесь явно.
void LaunchKernel(SobelVariant variant, int block_x, int block_y,
                  const unsigned char* d_input, unsigned char* d_output,
                  int width, int height) {
  dim3 block(block_x, block_y);
  dim3 grid((width + block_x - 1) / block_x, (height + block_y - 1) / block_y);
  bool optimized = variant == SobelVariant::kSharedOpt;

  if (variant == SobelVariant::kGlobal) {
    SobelGlobalKernel<<<grid, block>>>(d_input, d_output, width, height);
  } else if (block_x == 8 && block_y == 8) {
    LaunchShared<8, 8>(optimized, grid, d_input, d_output, width, height);
  } else if (block_x == 16 && block_y == 16) {
    LaunchShared<16, 16>(optimized, grid, d_input, d_output, width, height);
  } else if (block_x == 32 && block_y == 8) {
    LaunchShared<32, 8>(optimized, grid, d_input, d_output, width, height);
  } else if (block_x == 32 && block_y == 32) {
    LaunchShared<32, 32>(optimized, grid, d_input, d_output, width, height);
  } else {
    std::fprintf(stderr, "Unsupported block %dx%d for shared kernel\n", block_x,
                 block_y);
    std::exit(1);
  }
  Check(cudaGetLastError());
}

}  // namespace

void SobelOnGpu(const std::vector<unsigned char>& input, int width, int height,
                SobelVariant variant, std::vector<unsigned char>* output) {
  const size_t bytes = static_cast<size_t>(width) * height;
  output->resize(bytes);

  // Память на GPU.
  unsigned char* d_input = nullptr;
  unsigned char* d_output = nullptr;
  Check(cudaMalloc(&d_input, bytes));
  Check(cudaMalloc(&d_output, bytes));

  // CPU -> GPU.
  Check(cudaMemcpy(d_input, input.data(), bytes, cudaMemcpyHostToDevice));

  // Запуск ядра с блоком по умолчанию.
  LaunchKernel(variant, default_block, default_block, d_input, d_output, width,
               height);

  // GPU -> CPU. Здесь же ждём окончания ядра.
  Check(cudaMemcpy(output->data(), d_output, bytes, cudaMemcpyDeviceToHost));
  Check(cudaDeviceSynchronize());

  Check(cudaFree(d_input));
  Check(cudaFree(d_output));
}

float TimeSobelKernel(const unsigned char* d_input, unsigned char* d_output,
                      int width, int height, SobelVariant variant, int block_x,
                      int block_y) {
  cudaEvent_t start;
  cudaEvent_t stop;
  Check(cudaEventCreate(&start));
  Check(cudaEventCreate(&stop));

  // Время считаем только вокруг запуска ядра, без копирований.
  Check(cudaEventRecord(start));
  LaunchKernel(variant, block_x, block_y, d_input, d_output, width, height);
  Check(cudaEventRecord(stop));
  Check(cudaEventSynchronize(stop));

  float milliseconds = 0.0f;
  Check(cudaEventElapsedTime(&milliseconds, start, stop));
  Check(cudaEventDestroy(start));
  Check(cudaEventDestroy(stop));
  return milliseconds;
}
