// Маленькая проверка своего GPU Reduce (см. задание, раздел "Как
// проверить обучение": "Проверьте Reduce отдельно на одном элементе,
// неполном блоке, нескольких блоках и случайных данных. Эталон — готовая
// редукция, например из Thrust или ML-библиотеки.").
//
// Это НЕ часть программы submission и не требуется проверкой CI — просто
// удобный способ убедиться локально, что LaunchColumnWeightedSum
// (kernels.cu) считает сумму правильно в разных случаях (здесь — частный
// случай n_cols=1, то есть обычная редукция "список чисел -> одно число",
// как и используется для db2 в mlp.cu). Два эталона: 1) thrust::reduce
// — готовая GPU-редукция, как явно просит задание; 2) сумма на CPU в
// double — дополнительная, более строгая проверка (double не накапливает
// свою ошибку округления поверх проверяемой суммы float).
//
// Запуск:
//   cmake --build build --target test_reduce
//   ./build/test_reduce

#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/reduce.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "kernels.h"

namespace {

bool CheckCase(const char* name, const std::vector<float>& h_data) {
  int n = static_cast<int>(h_data.size());

  float* d_data = nullptr;
  float* d_result = nullptr;
  cudaMalloc(&d_data, n * sizeof(float));
  cudaMalloc(&d_result, sizeof(float));
  cudaMemcpy(d_data, h_data.data(), n * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemset(d_result, 0, sizeof(float));

  LaunchColumnWeightedSum(d_data, n, /*n_cols=*/1, /*row_scale=*/nullptr,
                          d_result);

  float gpu_sum = 0.0f;
  cudaMemcpy(&gpu_sum, d_result, sizeof(float), cudaMemcpyDeviceToHost);

  // Эталон 1: thrust::reduce — готовая GPU-редукция той же памяти.
  thrust::device_ptr<float> dev_ptr(d_data);
  float thrust_sum = thrust::reduce(dev_ptr, dev_ptr + n, 0.0f);

  cudaFree(d_data);
  cudaFree(d_result);

  // Эталон 2: сумма на CPU в double, построже thrust (там тоже float).
  double cpu_sum = 0.0;
  for (float v : h_data) {
    cpu_sum += v;
  }

  // Абсолютный + относительный допуск: сумма float по большому n
  // не обязана совпасть с double-суммой до последнего бита.
  double tol = 1e-3 * std::fabs(cpu_sum) + 1e-3;
  bool ok_vs_cpu = std::fabs(static_cast<double>(gpu_sum) - cpu_sum) <= tol;
  bool ok_vs_thrust =
      std::fabs(static_cast<double>(gpu_sum) - thrust_sum) <= tol;
  bool ok = ok_vs_cpu && ok_vs_thrust;

  std::printf("[%s] n=%d gpu=%.6f thrust=%.6f cpu=%.6f -> %s\n", name, n,
              gpu_sum, thrust_sum, cpu_sum, ok ? "OK" : "FAIL");
  return ok;
}

}  // namespace

int main() {
  bool all_ok = true;

  // Один элемент.
  all_ok &= CheckCase("single element", {42.0f});

  // Неполный блок (меньше 256 потоков в блоке).
  {
    std::vector<float> data(37);
    for (int i = 0; i < 37; ++i) {
      data[i] = static_cast<float>(i + 1);
    }
    all_ok &= CheckCase("incomplete block (37)", data);
  }

  // Несколько блоков (ровно 256 — один блок, и 256*3 + 10 — три с
  // хвостом).
  {
    std::vector<float> data(256, 1.0f);
    all_ok &= CheckCase("exactly one full block (256)", data);
  }
  {
    std::vector<float> data(256 * 3 + 10, 1.0f);
    all_ok &= CheckCase("several blocks with tail (778)", data);
  }

  // Случайные данные, несколько тысяч элементов.
  {
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
    std::vector<float> data(10000);
    for (float& v : data) {
      v = dist(rng);
    }
    all_ok &= CheckCase("random data (10000)", data);
  }

  if (all_ok) {
    std::printf("Все проверки Reduce пройдены.\n");
    return 0;
  }
  std::printf("Есть проваленные проверки Reduce.\n");
  return 1;
}