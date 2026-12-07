#include <algorithm>
#include <iomanip>
#include <iostream>
#include <stdexcept>

#include "kernels.h"
#include "utils.h"

namespace {

// Имена констант следуют соглашению лабораторной UPPER_SNAKE_CASE.
// NOLINTBEGIN(readability-identifier-naming)
constexpr int BANK_BLOCKS = 1024;
constexpr int BANK_WARMUPS = 5;
constexpr int BANK_REPEATS = 25;
// NOLINTEND(readability-identifier-naming)

float TimeSharedReads(float* d_sums, int padding, cudaEvent_t start,
                      cudaEvent_t stop) {
  const std::size_t shared_bytes =
      BANK_WIDTH * (BANK_WIDTH + padding) * sizeof(float);

  CheckCuda(cudaEventRecord(start), "cudaEventRecord(start)");
  ReadSharedColumns<<<BANK_BLOCKS, BANK_THREADS, shared_bytes>>>(d_sums,
                                                                 padding);
  CheckCuda(cudaGetLastError(), "ReadSharedColumns launch");
  CheckCuda(cudaEventRecord(stop), "cudaEventRecord(stop)");
  CheckCuda(cudaEventSynchronize(stop), "cudaEventSynchronize");
  return ElapsedTime(start, stop);
}

void CheckSharedSums(const float* d_sums) {
  std::vector<float> h_sums(BANK_BLOCKS * BANK_THREADS);
  CheckCuda(cudaMemcpy(h_sums.data(), d_sums, h_sums.size() * sizeof(float),
                       cudaMemcpyDeviceToHost),
            "copy bank benchmark result");

  for (std::size_t idx = 0; idx < h_sums.size(); ++idx) {
    const int warp = (idx % BANK_THREADS) / BANK_WIDTH;
    // Каждая строка столбца прочитана BANK_READS / BANK_WIDTH раз.
    const float expected = BANK_READS * ((BANK_WIDTH - 1) / 2.0f + warp);
    if (h_sums[idx] != expected) {
      throw std::runtime_error("Incorrect shared-memory sum");
    }
  }
}

}  // namespace

int main() {
  float* d_sums = nullptr;
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  int exit_code = 0;
  try {
    const std::size_t bytes = BANK_BLOCKS * BANK_THREADS * sizeof(float);
    CheckCuda(cudaMalloc(&d_sums, bytes), "cudaMalloc(sums)");
    CheckCuda(cudaEventCreate(&start), "cudaEventCreate(start)");
    CheckCuda(cudaEventCreate(&stop), "cudaEventCreate(stop)");

    for (int padding : {0, 1}) {
      for (int warmup = 0; warmup < BANK_WARMUPS; ++warmup) {
        TimeSharedReads(d_sums, padding, start, stop);
      }

      std::vector<double> samples;
      for (int repeat = 0; repeat < BANK_REPEATS; ++repeat) {
        samples.push_back(TimeSharedReads(d_sums, padding, start, stop));
      }

      CheckSharedSums(d_sums);
      std::cout << std::fixed << std::setprecision(4)
                << "stride=" << BANK_WIDTH + padding
                << " warmups=" << BANK_WARMUPS << " repeats=" << BANK_REPEATS
                << " kernel_ms=" << Median(samples) << " | PASS\n";
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    exit_code = 1;
  }

  for (cudaEvent_t event : {stop, start}) {
    if (event != nullptr) {
      exit_code = std::max(exit_code, ReportCudaStatus(cudaEventDestroy(event),
                                                       "cudaEventDestroy"));
    }
  }
  if (d_sums != nullptr) {
    exit_code =
        std::max(exit_code, ReportCudaStatus(cudaFree(d_sums), "cudaFree"));
  }
  return exit_code;
}
