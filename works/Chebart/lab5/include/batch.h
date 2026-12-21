#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "utils.h"

struct Augmentation {
  int top;
  int left;
  bool flip;
};

constexpr int CROP_PADDING = 4;
constexpr Augmentation NO_AUGMENTATION{CROP_PADDING, CROP_PADDING, false};

struct BatchMetrics {
  float loss_sum;
  int correct;
};

struct Batch {
  std::uint8_t* h_pixels = nullptr;
  std::uint8_t* d_pixels = nullptr;
  float* h_inputs = nullptr;
  float* d_inputs = nullptr;
  int* h_labels = nullptr;
  int* d_labels = nullptr;
  int* d_predictions = nullptr;
  Augmentation* h_crops = nullptr;
  Augmentation* d_crops = nullptr;
  BatchMetrics* d_metrics = nullptr;
  std::size_t gpu_bytes = 0;
};

void PrepareBatch(Batch& batch, int capacity, bool cpu_normalization);
void StageBatch(Batch& batch, const Dataset& data, const int* h_order,
                int offset, int batch_size,
                const Augmentation* h_crops = nullptr);
void UploadBatch(Batch& batch, int batch_size, int block_size,
                 cudaStream_t stream);
void ReleaseBatch(Batch& batch);
