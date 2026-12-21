#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "batch.h"
#include "utils.h"

namespace {

__host__ __device__ int ReflectCoordinate(int coordinate) {
  if (coordinate < 0) {
    return -coordinate;
  }
  if (coordinate >= IMAGE_SIZE) {
    return 2 * (IMAGE_SIZE - 1) - coordinate;
  }
  return coordinate;
}

__host__ __device__ int SourcePixel(int pixel, Augmentation crop) {
  // В NCHW весь канал хранится подряд, а столбец меняется быстрее строки.
  const int channel = pixel / (IMAGE_SIZE * IMAGE_SIZE);
  const int row = pixel / IMAGE_SIZE % IMAGE_SIZE;
  const int col = pixel % IMAGE_SIZE;
  // Отражаем столбцы внутри окна, затем переводим координаты в исходное RGB.
  const int source_row = ReflectCoordinate(row + crop.top - CROP_PADDING);
  const int crop_col = crop.flip ? IMAGE_SIZE - 1 - col : col;
  const int source_col = ReflectCoordinate(crop_col + crop.left - CROP_PADDING);
  return (channel * IMAGE_SIZE + source_row) * IMAGE_SIZE + source_col;
}

__host__ __device__ float NormalizedPixel(std::uint8_t pixel, int channel) {
  // Статистики рассчитаны только на 45 000 исходных изображений train.
  constexpr float MEAN[]{0.50704209f, 0.48662090f, 0.44129163f};
  constexpr float STDDEV[]{0.26725826f, 0.25643578f, 0.27614625f};
  return (static_cast<float>(pixel) / 255.0f - MEAN[channel]) / STDDEV[channel];
}

__global__ void NormalizePixels(const std::uint8_t* d_pixels, float* d_inputs,
                                const Augmentation* d_crops, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    // Поток записывает один FP32. При обрезке соседние выходы могут
    // читать байты по разные стороны границы отражения.
    const int item = idx / IMAGE_PIXELS;
    const int pixel = idx % IMAGE_PIXELS;
    const int source = item * IMAGE_PIXELS + SourcePixel(pixel, d_crops[item]);
    d_inputs[idx] =
        NormalizedPixel(d_pixels[source], pixel / (IMAGE_SIZE * IMAGE_SIZE));
  }
}

}  // namespace

void PrepareBatch(Batch& batch, int capacity, bool cpu_normalization) {
  const std::size_t n = capacity * IMAGE_PIXELS;
  if (cpu_normalization) {
    CheckCuda(cudaMallocHost(&batch.h_inputs, n * sizeof(float)),
              "allocate pinned inputs");
  } else {
    CheckCuda(cudaMallocHost(&batch.h_pixels, n), "allocate pinned pixels");
    CheckCuda(cudaMalloc(&batch.d_pixels, n), "allocate raw pixels");
    const std::size_t crop_bytes = capacity * sizeof(Augmentation);
    CheckCuda(cudaMallocHost(&batch.h_crops, crop_bytes),
              "allocate pinned crops");
    CheckCuda(cudaMalloc(&batch.d_crops, crop_bytes), "allocate crops");
    batch.gpu_bytes += n + crop_bytes;
  }

  CheckCuda(cudaMallocHost(&batch.h_labels, capacity * sizeof(int)),
            "allocate pinned labels");
  CheckCuda(cudaMalloc(&batch.d_inputs, n * sizeof(float)), "allocate inputs");
  CheckCuda(cudaMalloc(&batch.d_labels, capacity * sizeof(int)),
            "allocate labels");
  CheckCuda(cudaMalloc(&batch.d_predictions, capacity * sizeof(int)),
            "allocate predictions");
  CheckCuda(cudaMalloc(&batch.d_metrics, sizeof(BatchMetrics)),
            "allocate metrics");
  batch.gpu_bytes +=
      n * sizeof(float) + 2 * capacity * sizeof(int) + sizeof(BatchMetrics);
}

void StageBatch(Batch& batch, const Dataset& data, const int* h_order,
                int offset, int batch_size, const Augmentation* h_crops) {
  PushRange("prepare batch (CPU)");
  for (int item = 0; item < batch_size; ++item) {
    const int idx = h_order == nullptr ? offset + item : h_order[offset + item];
    const auto* h_source =
        data.h_pixels.data() + static_cast<std::size_t>(idx) * IMAGE_PIXELS;
    const int destination = item * IMAGE_PIXELS;
    const Augmentation crop =
        h_crops == nullptr ? NO_AUGMENTATION : h_crops[item];
    if (batch.h_inputs != nullptr) {
      for (int pixel = 0; pixel < IMAGE_PIXELS; ++pixel) {
        const int channel = pixel / (IMAGE_SIZE * IMAGE_SIZE);
        batch.h_inputs[destination + pixel] =
            NormalizedPixel(h_source[SourcePixel(pixel, crop)], channel);
      }
    } else {
      std::memcpy(batch.h_pixels + destination, h_source, IMAGE_PIXELS);
      batch.h_crops[item] = crop;
    }
    batch.h_labels[item] = data.h_labels[idx];
  }
  PopRange();
}

void UploadBatch(Batch& batch, int batch_size, int block_size,
                 cudaStream_t stream) {
  PushRange("H2D and normalization");
  const int n = batch_size * IMAGE_PIXELS;
  if (batch.h_inputs != nullptr) {
    CheckCuda(cudaMemcpyAsync(batch.d_inputs, batch.h_inputs, n * sizeof(float),
                              cudaMemcpyHostToDevice, stream),
              "upload normalized pixels");
  } else {
    CheckCuda(cudaMemcpyAsync(batch.d_pixels, batch.h_pixels, n,
                              cudaMemcpyHostToDevice, stream),
              "upload raw pixels");
    CheckCuda(cudaMemcpyAsync(batch.d_crops, batch.h_crops,
                              batch_size * sizeof(Augmentation),
                              cudaMemcpyHostToDevice, stream),
              "upload crop parameters");
    NormalizePixels<<<(n + block_size - 1) / block_size, block_size, 0,
                      stream>>>(batch.d_pixels, batch.d_inputs, batch.d_crops,
                                n);
    CheckCuda(cudaGetLastError(), "normalize pixels");
  }
  CheckCuda(
      cudaMemcpyAsync(batch.d_labels, batch.h_labels, batch_size * sizeof(int),
                      cudaMemcpyHostToDevice, stream),
      "upload labels");
  PopRange();
}

void ReleaseBatch(Batch& batch) {
  if (batch.h_inputs != nullptr) {
    cudaFreeHost(batch.h_inputs);
  } else {
    cudaFreeHost(batch.h_pixels);
    cudaFreeHost(batch.h_crops);
    cudaFree(batch.d_pixels);
    cudaFree(batch.d_crops);
  }
  cudaFreeHost(batch.h_labels);
  cudaFree(batch.d_inputs);
  cudaFree(batch.d_labels);
  cudaFree(batch.d_predictions);
  cudaFree(batch.d_metrics);
}
