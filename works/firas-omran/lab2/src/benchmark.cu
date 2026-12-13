#include <cublas_v2.h>

#include <cstddef>
#include <exception>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "benchmark.h"
#include "kernels.h"

namespace {

void CheckBlas(cublasStatus_t status, const char* operation) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(operation) + ": cuBLAS status " +
                             std::to_string(static_cast<int>(status)));
  }
}

class BlasHandle {
 public:
  BlasHandle() { CheckBlas(cublasCreate(&handle_), "cublasCreate"); }
  ~BlasHandle() { cublasDestroy(handle_); }
  BlasHandle(const BlasHandle&) = delete;
  BlasHandle& operator=(const BlasHandle&) = delete;
  cublasHandle_t Get() const { return handle_; }

 private:
  cublasHandle_t handle_;
};

void LaunchBlas(cublasHandle_t handle, const float* a, const float* b, float* c,
                Shape shape) {
  const float alpha = 1.0f;
  const float beta = 0.0f;
  // Row-major C is the same buffer as column-major C^T = B^T A^T.
  CheckBlas(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, shape.n, shape.m,
                         shape.k, &alpha, b, CUDA_R_32F, shape.n, a, CUDA_R_32F,
                         shape.k, &beta, c, CUDA_R_32F, shape.n,
                         CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT),
            "cublasGemmEx");
}

void FillAndUpload(const DeviceBuffer& gpu, std::size_t count,
                   std::mt19937& generator) {
  std::vector<float> data(count);
  std::uniform_int_distribution<int> value(-4, 4);
  for (float& element : data) {
    element = static_cast<float>(value(generator));
  }
  gpu.Upload(data.data());
}

void PrintGemmRow(Shape shape, const char* name, float ms,
                  const char* tile_name, const cudaFuncAttributes* attrs) {
  const double gflops = 2.0 * shape.m * shape.k * shape.n / (ms * 1e6);
  std::cout << "| " << shape.m << 'x' << shape.k << 'x' << shape.n << " | "
            << name << " | " << tile_name << " | " << ms << " | " << gflops
            << " | ";
  if (attrs) {
    std::cout << attrs->sharedSizeBytes << " | " << attrs->numRegs << " |\n";
  } else {
    std::cout << "— | — |\n";
  }
}

void BenchmarkOwn(const DeviceBuffer& a, const DeviceBuffer& b,
                  const DeviceBuffer& c, Shape shape, Mode mode, int tile) {
  const auto attributes = MatmulAttributes(mode, tile);
  const auto name = mode == Mode::naive ? "naive" : "tiled";
  const float ms = Measure(
      [&] { LaunchMatmul(a.Data(), b.Data(), c.Data(), shape, mode, tile); });
  const std::string tile_name = std::to_string(tile);
  PrintGemmRow(shape, name, ms, tile_name.c_str(), &attributes);
}

void CheckBlasLayout(const DeviceBuffer& a, const DeviceBuffer& b,
                     const DeviceBuffer& c, Shape shape, cublasHandle_t handle,
                     std::size_t count) {
  std::vector<float> own(count);
  std::vector<float> reference(count);
  LaunchMatmul(a.Data(), b.Data(), c.Data(), shape, Mode::tiled, 16);
  c.Download(own.data());
  LaunchBlas(handle, a.Data(), b.Data(), c.Data(), shape);
  c.Download(reference.data());
  // Small integer inputs make all partial sums exact at these sizes.
  if (own != reference) {
    throw std::runtime_error(
        "tiled and cuBLAS results differ on integer inputs");
  }
}

void BenchmarkShape(Shape shape, cublasHandle_t handle) {
  const auto a_count = static_cast<std::size_t>(shape.m) * shape.k;
  const auto b_count = static_cast<std::size_t>(shape.k) * shape.n;
  const auto c_count = static_cast<std::size_t>(shape.m) * shape.n;
  const DeviceBuffer a(a_count);
  const DeviceBuffer b(b_count);
  const DeviceBuffer c(c_count);
  std::mt19937 generator(2026);
  FillAndUpload(a, a_count, generator);
  FillAndUpload(b, b_count, generator);
  CheckBlasLayout(a, b, c, shape, handle, c_count);

  for (int tile : {8, 16, 32}) {
    BenchmarkOwn(a, b, c, shape, Mode::naive, tile);
    BenchmarkOwn(a, b, c, shape, Mode::tiled, tile);
  }
  const float ms =
      Measure([&] { LaunchBlas(handle, a.Data(), b.Data(), c.Data(), shape); });
  PrintGemmRow(shape, "cuBLAS FP32", ms, "—", nullptr);
}

void RunBenchmarks() {
  const BlasHandle handle;
  int version = 0;
  CheckBlas(cublasGetVersion(handle.Get(), &version), "cublasGetVersion");
  std::cout << "cuBLAS version: " << version
            << ", compute: CUBLAS_COMPUTE_32F_PEDANTIC\n\n"
            << std::fixed << std::setprecision(6)
            << "| MxKxN | Режим | Блок | Время, мс | GFLOP/s | Shared, байт | "
               "Регистров/поток |\n"
            << "| --- | --- | --- | --- | --- | --- | --- |\n";
  BenchmarkShape({127, 65, 257}, handle.Get());
  BenchmarkShape({256, 256, 256}, handle.Get());
  BenchmarkShape({1024, 1024, 1024}, handle.Get());
  RunBankExperiment();
}

}  // namespace

int main() {
  try {
    RunBenchmarks();
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
