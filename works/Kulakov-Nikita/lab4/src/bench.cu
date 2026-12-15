#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

#include "cuda_check.h"
#include "network.h"

namespace {

float Measure(int batch, bool fused, const std::vector<float> &x,
              const std::vector<float> &y) {
  lab4::Network network(batch, 2026, fused);
  for (int i = 0; i < 5; ++i) {
    network.TrainBatch(x, y, 0.1f);
    CUDA_CHECK(cudaDeviceSynchronize());
  }

  std::vector<double> times;
  for (int i = 0; i < 30; ++i) {
    auto start = std::chrono::steady_clock::now();
    network.TrainBatch(x, y, 0.1f);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto finish = std::chrono::steady_clock::now();
    times.push_back(
        std::chrono::duration<double, std::milli>(finish - start).count());
  }
  std::sort(times.begin(), times.end());
  return static_cast<float>((times[14] + times[15]) / 2.0);
}

}  // namespace

int main() {
  try {
    std::mt19937 generator(2026);
    std::uniform_real_distribution<float> distribution(-3.14159265f,
                                                       3.14159265f);
    std::cout << "batch,reduce,median_step_ms\n";
    for (int batch : {16, 32, 64, 128}) {
      std::vector<float> x(batch);
      std::vector<float> y(batch);
      for (int i = 0; i < batch; ++i) {
        x[i] = distribution(generator);
        y[i] = std::sin(x[i]);
      }
      float separate = Measure(batch, false, x, y);
      float fused = Measure(batch, true, x, y);
      std::cout << batch << ",separate," << std::setprecision(6) << separate
                << '\n';
      std::cout << batch << ",fused," << std::setprecision(6) << fused << '\n';
    }
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
