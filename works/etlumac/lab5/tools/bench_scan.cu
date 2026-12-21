// bench_scan — измеряет время exclusive Scan + scatter (CollectErrorIndices)
// отдельно от модели, как отдельное требование задания ("Измерьте
// scan/compaction отдельно от модели"). tests/test_scan.cu проверяет только
// корректность на маленьких размерах; здесь — чистое время на реалистичных
// размерах (как val/test/train CIFAR-100), без forward/backward/cuDNN
// вообще — только синтетические predictions/labels на GPU.
//
// Использование:
//   ./build/bench_scan [error_rate=0.4] [repeats=200]
//
// Печатает для нескольких n (1000, 5000, 10000, 45000 — размеры наших
// train/val/test) среднее время одного вызова CollectErrorIndices в
// микросекундах, измеренное cudaEvent (чистое время GPU, без учёта времени
// подготовки данных на хосте), и throughput в элементах/мс.

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "kernels.h"

namespace {

double BenchOne(int n, double error_rate, int repeats, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> coin(0.0, 1.0);
  std::uniform_int_distribution<int> label_dist(0, 99);

  std::vector<int> labels(n), predictions(n), original_indices(n);
  for (int i = 0; i < n; ++i) {
    labels[i] = label_dist(rng);
    original_indices[i] = i;
    bool is_error = coin(rng) < error_rate;
    predictions[i] = is_error ? (labels[i] + 1) % 100 : labels[i];
  }

  int *d_predictions = nullptr, *d_labels = nullptr,
      *d_original_indices = nullptr, *d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_predictions, n * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_labels, n * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_original_indices, n * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(int)));
  CUDA_CHECK(cudaMemcpy(d_predictions, predictions.data(), n * sizeof(int),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_labels, labels.data(), n * sizeof(int),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_original_indices, original_indices.data(),
                        n * sizeof(int), cudaMemcpyHostToDevice));

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  // Один прогон "вхолостую" — не считаем в среднее: первый вызов захватывает
  // издержки первого запуска модулей CUDA (как при прогреве JIT), это не
  // имеет отношения к стоимости самого Scan.
  CollectErrorIndices(d_predictions, d_labels, d_original_indices, n, d_out);
  CUDA_CHECK(cudaDeviceSynchronize());

  CUDA_CHECK(cudaEventRecord(start));
  for (int r = 0; r < repeats; ++r) {
    CollectErrorIndices(d_predictions, d_labels, d_original_indices, n, d_out);
  }
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));

  float total_ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaFree(d_predictions);
  cudaFree(d_labels);
  cudaFree(d_original_indices);
  cudaFree(d_out);

  return static_cast<double>(total_ms) / repeats;  // мс на один вызов
}

}  // namespace

int main(int argc, char** argv) {
  double error_rate = argc > 1 ? std::atof(argv[1]) : 0.4;
  int repeats = argc > 2 ? std::atoi(argv[2]) : 200;

  const int sizes[] = {1000, 5000, 10000, 45000};
  std::printf(
      "CollectErrorIndices (exclusive Scan + scatter), error_rate=%.2f, "
      "%d повторов на размер, среднее время GPU-вычисления через cudaEvent:\n",
      error_rate, repeats);
  std::printf("%10s  %12s  %15s\n", "n", "время, мкс", "элементов/мс");
  for (int n : sizes) {
    double ms = BenchOne(n, error_rate, repeats, /*seed=*/123);
    double us = ms * 1000.0;
    double throughput = n / ms;
    std::printf("%10d  %12.2f  %15.1f\n", n, us, throughput);
  }
  return 0;
}