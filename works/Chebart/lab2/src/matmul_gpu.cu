#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

#include "matmul_gpu.h"

void CheckCublas(cublasStatus_t status, const char* operation) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(operation) + ": cuBLAS status " +
                             std::to_string(status));
  }
}

LaunchConfig MakeLaunch(MatmulShape shape, int tile, const char* mode) {
  const unsigned int num_columns = 1 + (shape.n - 1) / tile;
  const unsigned int num_rows = 1 + (shape.m - 1) / tile;
  const std::size_t num_blocks =
      static_cast<std::size_t>(num_rows) * num_columns;
  if (num_blocks > std::numeric_limits<int>::max()) {
    throw std::runtime_error("Matrix requires too many CUDA blocks");
  }

  // Высокую сетку делим на слои, чтобы не превысить предел CUDA по оси Y.
  constexpr unsigned int MAX_GRID_ROWS = 65535;
  const unsigned int num_layers = 1 + (num_rows - 1) / MAX_GRID_ROWS;
  const unsigned int rows_per_layer = 1 + (num_rows - 1) / num_layers;
  return {dim3(num_columns, rows_per_layer, num_layers), dim3(tile, tile),
          mode};
}

void ComputeMatmul(const LaunchConfig& launch, MatmulShape shape,
                   const DeviceMatrices& device, cublasHandle_t handle) {
  const std::string_view mode = launch.mode;
  if (mode == "naive") {
    NaiveMatmul<<<launch.grid, launch.block>>>(device.d_a, device.d_b,
                                               device.d_c, shape);
  } else if (mode == "tiled") {
    const std::size_t shared_bytes =
        2 * launch.block.x * launch.block.y * sizeof(float);
    TiledMatmul<<<launch.grid, launch.block, shared_bytes>>>(
        device.d_a, device.d_b, device.d_c, shape);
  } else {
    const float alpha = 1.0f;
    const float beta = 0.0f;

    // Те же буферы в column-major представляют B^T и A^T.
    // Поэтому cuBLAS записывает C^T = B^T * A^T в row-major буфер C.
    CheckCublas(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, shape.n, shape.m,
                             shape.k, &alpha, device.d_b, CUDA_R_32F, shape.n,
                             device.d_a, CUDA_R_32F, shape.k, &beta, device.d_c,
                             CUDA_R_32F, shape.n, CUBLAS_COMPUTE_32F_PEDANTIC,
                             CUBLAS_GEMM_DEFAULT),
                "cublasGemmEx");
  }
  CheckCuda(cudaGetLastError(), "matmul launch");
}

namespace {

void AllocateMatrices(const InputMatrices& input, DeviceMatrices& device,
                      std::size_t result_size) {
  CheckCuda(cudaMalloc(&device.d_a, input.h_a.size() * sizeof(float)),
            "cudaMalloc(A)");
  CheckCuda(cudaMalloc(&device.d_b, input.h_b.size() * sizeof(float)),
            "cudaMalloc(B)");
  CheckCuda(cudaMalloc(&device.d_c, result_size * sizeof(float)),
            "cudaMalloc(C)");
}

void PrintKernelResources() {
  cudaFuncAttributes naive{};
  cudaFuncAttributes tiled{};
  CheckCuda(cudaFuncGetAttributes(&naive, NaiveMatmul), "attributes naive");
  CheckCuda(cudaFuncGetAttributes(&tiled, TiledMatmul), "attributes tiled");
  std::cout << "Registers per thread | naive=" << naive.numRegs
            << " tiled=" << tiled.numRegs << '\n';
}

}  // namespace

void PrepareGpu(const InputMatrices& input, DeviceMatrices& device,
                TimingEvents& events, cublasHandle_t& handle,
                std::size_t result_size, const Options& options) {
  const auto start = std::chrono::steady_clock::now();
  AllocateMatrices(input, device, result_size);

  for (auto* event : {&events.start, &events.h2d_done, &events.compute_done,
                      &events.d2h_done}) {
    CheckCuda(cudaEventCreate(event), "cudaEventCreate");
  }

  if (!options.experiments.empty()) {
    CheckCublas(cublasCreate(&handle), "cublasCreate");
    const std::chrono::duration<double, std::milli> setup =
        std::chrono::steady_clock::now() - start;
    const MatmulShape shape = input.shape;
    std::cout << "M K N: " << shape.m << ' ' << shape.k << ' ' << shape.n
              << " | CUDA setup_ms=" << setup.count() << '\n';
    PrintKernelResources();
  }
}

int ReleaseGpuResources(const DeviceMatrices& device,
                        const TimingEvents& events, cublasHandle_t handle) {
  int status = 0;
  if (handle != nullptr && cublasDestroy(handle) != CUBLAS_STATUS_SUCCESS) {
    std::cerr << "cublasDestroy failed\n";
    status = 1;
  }

  for (cudaEvent_t event :
       {events.d2h_done, events.compute_done, events.h2d_done, events.start}) {
    if (event != nullptr) {
      status |= ReportCudaStatus(cudaEventDestroy(event), "cudaEventDestroy");
    }
  }

  for (float* buffer : {device.d_c, device.d_b, device.d_a}) {
    if (buffer != nullptr) {
      status |= ReportCudaStatus(cudaFree(buffer), "cudaFree");
    }
  }
  return status;
}

void CheckResult(const std::vector<float>& h_c) {
  for (const float value : h_c) {
    if (!std::isfinite(value)) {
      throw std::runtime_error("Matmul produced a non-finite result");
    }
  }
}

double MaxDifference(const std::vector<float>& h_c,
                     const std::vector<float>& h_reference) {
  double difference = 0.0;
  for (std::size_t idx = 0; idx < h_c.size(); ++idx) {
    difference = std::max(
        difference, std::abs(static_cast<double>(h_c[idx]) - h_reference[idx]));
  }
  return difference;
}
