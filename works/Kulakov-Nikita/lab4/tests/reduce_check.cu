#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/reduce.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

#include "cuda_check.h"
#include "reduce.h"

int main() {
  try {
    const std::vector<int> sizes = {1,    7,    255,   256,    257,
                                    1000, 4096, 65536, 1000003};
    std::mt19937 generator(2026);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    int failures = 0;

    for (int count : sizes) {
      std::vector<float> host(count);
      double absolute_sum = 0.0;
      for (float &value : host) {
        value = distribution(generator);
        absolute_sum += std::abs(value);
      }

      float *device_input = nullptr;
      float *device_partial = nullptr;
      float *device_output = nullptr;
      CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&device_input),
                            count * sizeof(float)));
      CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&device_partial),
                            lab4::ReducePartialCount(count) * sizeof(float)));
      CUDA_CHECK(
          cudaMalloc(reinterpret_cast<void **>(&device_output), sizeof(float)));
      CUDA_CHECK(cudaMemcpy(device_input, host.data(), count * sizeof(float),
                            cudaMemcpyHostToDevice));

      lab4::ReduceSum(device_input, count, 1.0f, device_partial, device_output);
      float actual = 0.0f;
      CUDA_CHECK(cudaMemcpy(&actual, device_output, sizeof(float),
                            cudaMemcpyDeviceToHost));

      thrust::device_ptr<float> begin(device_input);
      double expected = thrust::reduce(thrust::device, begin, begin + count,
                                       0.0, thrust::plus<double>());
      double error = std::abs(static_cast<double>(actual) - expected);
      double tolerance = 1.0e-5 * std::max(1.0, absolute_sum);
      bool ok = error <= tolerance;
      std::cout << (ok ? "[ok] " : "[FAIL] ") << "n=" << count
                << " error=" << error << " tolerance=" << tolerance << '\n';
      failures += ok ? 0 : 1;

      cudaFree(device_output);
      cudaFree(device_partial);
      cudaFree(device_input);
    }

    std::cout << failures << " failures\n";
    return failures == 0 ? 0 : 1;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
