// Проверка exclusive Scan + scatter (CollectErrorIndices): сравниваем с
// CPU-эталоном (линейный проход "накопить индексы, где predictions !=
// labels") на нескольких размерах, включая края — пустой список ошибок,
// все элементы ошибочны, и n, не кратное размеру блока (256), — то самое,
// что по условию задания обязано работать без атомиков и без переноса
// offset-ов между блоками на CPU.

#include <cstdio>
#include <random>
#include <vector>

#include "kernels.h"

namespace {

std::vector<int> CpuErrorIndices(const std::vector<int>& predictions,
                                 const std::vector<int>& labels) {
  std::vector<int> result;
  for (std::size_t i = 0; i < predictions.size(); ++i) {
    if (predictions[i] != labels[i]) result.push_back(static_cast<int>(i));
  }
  return result;
}

// Запускает CollectErrorIndices на случайных predictions/labels заданного
// размера с заданной вероятностью ошибки и сверяет результат с CPU-эталоном
// поэлементно (порядок сохраняется по построению scatter, так что сравнение
// прямое, без сортировки).
bool RunCase(const char* name, int n, double error_rate, unsigned seed) {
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

  std::vector<int> expected = CpuErrorIndices(predictions, labels);

  int *d_predictions = nullptr, *d_labels = nullptr,
      *d_original_indices = nullptr, *d_out = nullptr;
  if (n > 0) {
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
  }

  int num_errors = CollectErrorIndices(d_predictions, d_labels,
                                       d_original_indices, n, d_out);

  bool ok = (num_errors == static_cast<int>(expected.size()));
  std::vector<int> gpu_result(num_errors);
  if (ok && num_errors > 0) {
    CUDA_CHECK(cudaMemcpy(gpu_result.data(), d_out, num_errors * sizeof(int),
                          cudaMemcpyDeviceToHost));
    for (int i = 0; i < num_errors; ++i) {
      if (gpu_result[i] != expected[i]) {
        ok = false;
        break;
      }
    }
  }

  if (ok) {
    std::printf("PASS %s: n=%d, ошибок=%d, индексы совпадают с CPU-эталоном\n",
                name, n, num_errors);
  } else {
    std::printf("FAIL %s: n=%d, ожидалось %zu ошибок, получено %d\n", name, n,
                expected.size(), num_errors);
  }

  cudaFree(d_predictions);
  cudaFree(d_labels);
  cudaFree(d_original_indices);
  cudaFree(d_out);
  return ok;
}

}  // namespace

int main() {
  bool ok = true;
  ok &= RunCase("пусто", 0, 0.0, 1);
  ok &= RunCase("без ошибок", 300, 0.0, 2);
  ok &= RunCase("все ошибки", 300, 1.0, 3);
  ok &= RunCase("один блок, не до конца", 200, 0.3, 4);  // < 256
  ok &= RunCase("ровно один блок", 256, 0.3, 5);         // = 256
  ok &= RunCase("граница между блоками", 257, 0.3, 6);   // 256 + 1
  ok &= RunCase("несколько блоков", 1000, 0.4, 7);       // 4 блока
  ok &= RunCase("много блоков, как весь CIFAR-100 test", 10000, 0.35, 8);

  if (ok) {
    std::printf("Все случаи Scan/scatter пройдены успешно.\n");
  }
  return ok ? 0 : 1;
}