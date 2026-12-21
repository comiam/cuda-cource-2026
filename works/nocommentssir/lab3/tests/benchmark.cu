#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "kernel.cuh"
#include "test.cuh"
#include "timer.cuh"

constexpr int warmup_iters = 10;
constexpr int measure_iters = 100;
constexpr int measure_batches = 5;

enum KernelMode { GLOBAL, SHARED };

struct PerformanceResult {
  float kernel = 0.0f;
  double mpixels = 0.0;
  double stddev = 0.0;
};

struct TestCase {
  int width;
  int height;
};

struct CorrectnessTestCase {
  std::string name;
  int width;
  int height;
};

struct BlockConfig {
  int x;
  int y;
};

constexpr BlockConfig blocks[] = {{16, 16}, {32, 8}, {32, 32}};

constexpr KernelMode modes[] = {GLOBAL, SHARED};

const char* GetModeName(KernelMode mode) {
  return mode == GLOBAL ? "GLOBAL" : "SHARED";
}

size_t GetSharedBytes(dim3 block) {
  return static_cast<size_t>(block.x + 2) * (2 * block.y + 2) *
         sizeof(unsigned char);
}

void ExecuteKernel(KernelMode mode, unsigned char* d_img, unsigned char* d_out,
                   int width, int height, dim3 block) {
  int output_height = mode == GLOBAL ? block.y : 2 * block.y;

  dim3 grid((width + block.x - 1) / block.x,
            (height + output_height - 1) / output_height);

  switch (mode) {
    case GLOBAL:
      SobelGlobal<<<grid, block>>>(d_img, d_out, width, height);
      break;

    case SHARED:
      if (block.x == 16 && block.y == 16) {
        SobelSharedOptimized<16, 16><<<grid, block, GetSharedBytes(block)>>>(
            d_img, d_out, width, height);
      } else if (block.x == 32 && block.y == 8) {
        SobelSharedOptimized<32, 8><<<grid, block, GetSharedBytes(block)>>>(
            d_img, d_out, width, height);
      } else if (block.x == 32 && block.y == 32) {
        SobelSharedOptimized<32, 32><<<grid, block, GetSharedBytes(block)>>>(
            d_img, d_out, width, height);
      } else {
        std::cerr << "Unsupported block configuration\n";
        std::exit(EXIT_FAILURE);
      }
      break;
  }

  Check(cudaGetLastError());
}

bool IsBlockSupported(KernelMode mode, dim3 block) {
  cudaFuncAttributes attr{};

  if (mode == GLOBAL) {
    Check(cudaFuncGetAttributes(&attr, SobelGlobal));
  } else {
    if (block.x == 16 && block.y == 16) {
      Check(cudaFuncGetAttributes(&attr, SobelSharedOptimized<16, 16>));
    } else if (block.x == 32 && block.y == 8) {
      Check(cudaFuncGetAttributes(&attr, SobelSharedOptimized<32, 8>));
    } else if (block.x == 32 && block.y == 32) {
      Check(cudaFuncGetAttributes(&attr, SobelSharedOptimized<32, 32>));
    } else {
      return false;
    }
  }

  int threads = block.x * block.y;

  return threads <= attr.maxThreadsPerBlock;
}

bool ReadBinary(const std::string& path, unsigned char* data, size_t bytes) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);

  if (!file) {
    std::cerr << "Cannot open: " << path << '\n';
    return false;
  }

  if (file.tellg() != static_cast<std::streamoff>(bytes)) {
    std::cerr << "Invalid file size: " << path << '\n';
    return false;
  }

  file.seekg(0);

  return static_cast<bool>(file.read(reinterpret_cast<char*>(data), bytes));
}

bool CheckKernelResult(KernelMode mode, unsigned char* h_result,
                       const unsigned char* d_out,
                       const unsigned char* h_reference, int width, int height,
                       dim3 block) {
  size_t bytes = static_cast<size_t>(width) * height;

  Check(cudaMemcpy(h_result, d_out, bytes, cudaMemcpyDeviceToHost));

  ComparisonResult result =
      CompareImages(h_result, h_reference, width, height, 5);

  std::cout << "  [" << GetModeName(mode) << " " << block.x << "x" << block.y
            << "] " << result.message << '\n';

  return result.passed;
}

bool RunSingleCorrectnessTest(const CorrectnessTestCase& test,
                              const std::string& data_dir) {
  int width = test.width;
  int height = test.height;

  size_t bytes = static_cast<size_t>(width) * height;

  std::cout << "\nImage: " << test.name << " (" << width << "x" << height
            << ")\n";

  std::vector<unsigned char> h_img(bytes);
  std::vector<unsigned char> h_result(bytes);
  std::vector<unsigned char> h_reference(bytes);

  if (!ReadBinary(data_dir + "/" + test.name + "_input.bin", h_img.data(),
                  bytes)) {
    return false;
  }

  if (!ReadBinary(data_dir + "/" + test.name + "_reference.bin",
                  h_reference.data(), bytes)) {
    return false;
  }

  unsigned char* d_img = nullptr;
  unsigned char* d_out = nullptr;

  Check(cudaMalloc(&d_img, bytes));
  Check(cudaMalloc(&d_out, bytes));

  Check(cudaMemcpy(d_img, h_img.data(), bytes, cudaMemcpyHostToDevice));

  bool success = true;

  for (const BlockConfig& config : blocks) {
    dim3 block(config.x, config.y);

    for (KernelMode mode : modes) {
      if (!IsBlockSupported(mode, block)) {
        continue;
      }

      Check(cudaMemset(d_out, 0xFF, bytes));

      ExecuteKernel(mode, d_img, d_out, width, height, block);

      Check(cudaDeviceSynchronize());

      success &= CheckKernelResult(mode, h_result.data(), d_out,
                                   h_reference.data(), width, height, block);
    }
  }

  Check(cudaFree(d_img));
  Check(cudaFree(d_out));

  return success;
}

bool RunCorrectnessTests(const std::string& data_dir) {
  std::ifstream file(data_dir + "/cases.txt");

  if (!file) {
    std::cerr << "Cannot open cases.txt\n";
    return false;
  }

  std::vector<CorrectnessTestCase> tests;
  CorrectnessTestCase test;

  while (file >> test.name >> test.width >> test.height) {
    if (test.width <= 0 || test.height <= 0) {
      std::cerr << "Invalid image dimensions\n";
      return false;
    }

    tests.push_back(test);
  }

  if (tests.size() != 6) {
    std::cerr << "Expected 6 test cases\n";
    return false;
  }

  int passed = 0;
  int failed = 0;

  std::cout << "\n=== SOBEL CORRECTNESS (SciPy) ===\n";

  for (const CorrectnessTestCase& test : tests) {
    if (RunSingleCorrectnessTest(test, data_dir)) {
      passed++;
    } else {
      failed++;
    }
  }

  std::cout << "\n========================================\n";
  std::cout << "Passed: " << passed << " / " << passed + failed << '\n';
  std::cout << "Failed: " << failed << '\n';
  std::cout << "Overall: " << (failed == 0 ? "PASS" : "FAIL") << '\n';

  return failed == 0;
}

PerformanceResult MeasureKer(KernelMode mode, unsigned char* d_img,
                             unsigned char* d_out, int width, int height,
                             dim3 block) {
  Timer timer;
  PerformanceResult result;

  for (int i = 0; i < warmup_iters; ++i) {
    ExecuteKernel(mode, d_img, d_out, width, height, block);
  }

  Check(cudaDeviceSynchronize());

  std::vector<float> times;

  for (int batch = 0; batch < measure_batches; ++batch) {
    timer.StartTimer();

    for (int i = 0; i < measure_iters; ++i) {
      ExecuteKernel(mode, d_img, d_out, width, height, block);
    }

    float elapsed = timer.StopTimer() / measure_iters;

    times.push_back(elapsed);
    result.kernel += elapsed;
  }

  result.kernel /= measure_batches;

  for (float time : times) {
    double diff = time - result.kernel;
    result.stddev += diff * diff;
  }

  result.stddev = std::sqrt(result.stddev / measure_batches);

  if (result.kernel > 0.0f) {
    result.mpixels =
        static_cast<double>(width) * height / (result.kernel * 1000.0);
  }

  return result;
}

void RunSinglePerformanceTest(int width, int height) {
  std::cout << "\nImage: " << width << "x" << height << '\n';

  size_t bytes = static_cast<size_t>(width) * height;

  unsigned char* h_img = GenerateTestData(width, height, 42);

  unsigned char* d_img = nullptr;
  unsigned char* d_out = nullptr;

  Check(cudaMalloc(&d_img, bytes));
  Check(cudaMalloc(&d_out, bytes));

  Check(cudaMemcpy(d_img, h_img, bytes, cudaMemcpyHostToDevice));

  std::cout << std::left << std::setw(12) << "Mode" << std::setw(12) << "Block"
            << std::setw(16) << "Time (ms)" << std::setw(16) << "Stddev (ms)"
            << std::setw(16) << "MPix/s" << std::setw(12) << "Speedup" << '\n';

  for (const BlockConfig& config : blocks) {
    dim3 block(config.x, config.y);

    float global_time = 0.0f;

    for (KernelMode mode : modes) {
      if (!IsBlockSupported(mode, block)) {
        continue;
      }

      PerformanceResult result =
          MeasureKer(mode, d_img, d_out, width, height, block);

      if (mode == GLOBAL) {
        global_time = result.kernel;
      }

      double speedup = 0.0;

      if (global_time > 0.0f && result.kernel > 0.0f) {
        speedup = global_time / result.kernel;
      }

      std::string block_name =
          std::to_string(config.x) + "x" + std::to_string(config.y);

      std::cout << std::fixed << std::setprecision(6) << std::left
                << std::setw(12) << GetModeName(mode) << std::setw(12)
                << block_name << std::setw(16) << result.kernel << std::setw(16)
                << result.stddev << std::setw(16) << result.mpixels
                << std::setw(12) << speedup << '\n';
    }
  }

  Check(cudaFree(d_img));
  Check(cudaFree(d_out));

  delete[] h_img;
}

void RunPerformanceTests() {
  const TestCase tests[] = {
      {256, 256}, {1024, 1024}, {2048, 2048}, {4096, 4096}, {1023, 2049}};

  std::cout << "\n=== SOBEL PERFORMANCE ===\n";
  std::cout << "Warmup iterations: " << warmup_iters << '\n';
  std::cout << "Measure iterations: " << measure_iters << '\n';
  std::cout << "Measure batches: " << measure_batches << '\n';

  for (const TestCase& test : tests) {
    RunSinglePerformanceTest(test.width, test.height);
  }
}

int main(int argc, char* argv[]) {
  std::string mode = argc > 1 ? argv[1] : "all";
  std::string data_dir = argc > 2 ? argv[2] : "data/test";

  if (mode != "all" && mode != "correctness" && mode != "performance") {
    std::cerr << "Usage: " << argv[0] << " [all|correctness|performance]"
              << " [test_data_dir]\n";

    return EXIT_FAILURE;
  }

  if (mode == "all" || mode == "correctness") {
    if (!RunCorrectnessTests(data_dir)) {
      return EXIT_FAILURE;
    }
  }

  if (mode == "all" || mode == "performance") {
    RunPerformanceTests();
  }

  return EXIT_SUCCESS;
}