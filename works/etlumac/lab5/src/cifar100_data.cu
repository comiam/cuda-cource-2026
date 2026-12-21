#include <algorithm>
#include <fstream>
#include <numeric>
#include <random>

#include "cifar100_data.h"

namespace {

// cifar_channel_mean/std в cifar100_data.h — обычные host-constexpr, у них
// нет адреса на устройстве, так что ядру они не видны напрямую. Держим
// отдельную device-копию тех же чисел в constant-памяти (она маленькая и
// кэшируется на всех потоках одинаково — ровно то, что нужно для такой
// общей для всего батча таблицы).
__constant__ float d_channel_mean[image_channels] = {0.5071f, 0.4865f, 0.4409f};
__constant__ float d_channel_std[image_channels] = {0.2673f, 0.2564f, 0.2762f};

// Один поток — один байт пикселя одного канала одного изображения батча:
// uint8 [0,255] -> float, нормализация по каналу. Раскладка входа и выхода
// совпадает (канал-за-каналом на изображение, затем изображения подряд) —
// это и есть NCHW.
__global__ void ConvertAndNormalizeKernel(const unsigned char* raw, float* out,
                                          int count) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = count * cifar_pixel_bytes;
  if (idx >= total) return;
  int channel = (idx % cifar_pixel_bytes) / cifar_pixels_per_channel;
  float value = static_cast<float>(raw[idx]) / 255.0f;
  out[idx] = (value - d_channel_mean[channel]) / d_channel_std[channel];
}

}  // namespace

bool LoadCifar100(const std::string& path, Cifar100Data* data) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file.is_open()) {
    return false;
  }
  std::streamsize size = file.tellg();
  if (size <= 0 || size % cifar_record_bytes != 0) {
    return false;
  }
  file.seekg(0, std::ios::beg);
  data->raw.resize(static_cast<std::size_t>(size));
  if (!file.read(reinterpret_cast<char*>(data->raw.data()), size)) {
    return false;
  }

  data->num_records = static_cast<int>(size / cifar_record_bytes);
  for (int i = 0; i < data->num_records; ++i) {
    const unsigned char* record =
        data->raw.data() + static_cast<std::size_t>(i) * cifar_record_bytes;
    // record[0] — coarse-метка (0-19), record[1] — fine-метка (0-99).
    if (record[0] >= 20 || record[1] >= num_classes) {
      return false;
    }
  }

  UseIdentityOrder(data);
  return true;
}

void UseIdentityOrder(Cifar100Data* data) {
  data->order.resize(data->num_records);
  std::iota(data->order.begin(), data->order.end(), 0);
}

void ShuffleEpoch(Cifar100Data* data, unsigned seed) {
  UseIdentityOrder(data);
  std::mt19937 rng(seed);
  std::shuffle(data->order.begin(), data->order.end(), rng);
}

void CopyBatchToDevice(const Cifar100Data& data, int begin, int count,
                       float* d_images, int* d_labels, int* d_original_indices,
                       unsigned char* d_scratch_pixels) {
  // Собираем кусок пикселей и меток на хосте в порядке data.order, затем
  // одной операцией копируем на GPU (датасеты лабораторной невелики, так
  // что сборка на CPU не становится узким местом по сравнению с остальным
  // шагом обучения — см. README, "Профилирование и оптимизация").
  std::vector<unsigned char> h_pixels(static_cast<std::size_t>(count) *
                                      cifar_pixel_bytes);
  std::vector<int> h_labels(count);
  std::vector<int> h_indices(count);

  for (int i = 0; i < count; ++i) {
    int record = data.order[begin + i];
    const unsigned char* record_ptr =
        data.raw.data() + static_cast<std::size_t>(record) * cifar_record_bytes;
    h_labels[i] = record_ptr[1];
    h_indices[i] = record;
    std::copy(
        record_ptr + 2, record_ptr + 2 + cifar_pixel_bytes,
        h_pixels.begin() + static_cast<std::size_t>(i) * cifar_pixel_bytes);
  }

  CUDA_CHECK(cudaMemcpy(d_scratch_pixels, h_pixels.data(), h_pixels.size(),
                        cudaMemcpyHostToDevice));

  int total_pixels = count * cifar_pixel_bytes;
  int threads = 256;
  int blocks = (total_pixels + threads - 1) / threads;
  ConvertAndNormalizeKernel<<<blocks, threads>>>(d_scratch_pixels, d_images,
                                                 count);

  CUDA_CHECK(cudaMemcpy(d_labels, h_labels.data(), count * sizeof(int),
                        cudaMemcpyHostToDevice));
  if (d_original_indices != nullptr) {
    CUDA_CHECK(cudaMemcpy(d_original_indices, h_indices.data(),
                          count * sizeof(int), cudaMemcpyHostToDevice));
  }
}