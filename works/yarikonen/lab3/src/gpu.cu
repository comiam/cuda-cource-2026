#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "gpu.hpp"
#include "kernels.cuh"

namespace {

void CudaCheck(cudaError_t result, const char *operation) {
  if (result != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(result));
  }
}

struct DeviceMemory {
  unsigned char *data = nullptr;
  explicit DeviceMemory(int size) {
    CudaCheck(cudaMalloc(&data, size), "cudaMalloc");
  }
  ~DeviceMemory() { cudaFree(data); }
};

struct Timer {
  cudaEvent_t start{}, stop{};
  ~Timer() {
    if (start) {
      cudaEventDestroy(start);
    }
    if (stop) {
      cudaEventDestroy(stop);
    }
  }
  void Init() {
    CudaCheck(cudaEventCreate(&start), "cudaEventCreate");
    CudaCheck(cudaEventCreate(&stop), "cudaEventCreate");
  }
  void Start() { CudaCheck(cudaEventRecord(start), "start"); }
  float Stop() {
    float ms;
    CudaCheck(cudaEventRecord(stop), "stop");
    CudaCheck(cudaEventSynchronize(stop), "synchronize");
    CudaCheck(cudaEventElapsedTime(&ms, start, stop), "elapsed time");
    return ms;
  }
};

void Launch(const unsigned char *gray, unsigned char *edges, int width,
            int height, const Options &options) {
  dim3 block(options.block_x, options.block_y);
  int tile_w = options.block_x;
  int tile_h = options.block_y;
  if (options.mode == Mode::shared1x8) {
    tile_w -= 2;  // Two columns only load halo.
  }
  if (options.mode == Mode::shared1x8 ||
      options.mode == Mode::shared1x8_strip) {
    tile_h *= pixels_per_thread;
  }
  dim3 grid((width - 1) / tile_w + 1, (height - 1) / tile_h + 1);
  int bytes = (tile_w + 2) * (tile_h + 2);
  if (options.mode == Mode::shared1x8) {
    SobelShared1x8<<<grid, block, bytes>>>(gray, edges, width, height);
  } else if (options.mode == Mode::shared1x8_strip) {
    SobelShared1x8Strip<<<grid, block, bytes>>>(gray, edges, width, height);
  } else if (options.mode == Mode::shared) {
    SobelShared<<<grid, block, bytes>>>(gray, edges, width, height);
  } else {
    SobelGlobal<<<grid, block>>>(gray, edges, width, height);
  }
  CudaCheck(cudaGetLastError(), "Sobel");
}

}  // namespace

Times RunGpu(const unsigned char *h_gray, unsigned char *h_edges, int width,
             int height, const Options &options) {
  int size = width * height;
  DeviceMemory d_gray(size), d_edges(size);
  Timer timer;
  timer.Init();
  Times times{};
  timer.Start();
  CudaCheck(cudaMemcpy(d_gray.data, h_gray, size, cudaMemcpyHostToDevice),
            "H2D");
  times.h2d = timer.Stop();

  if (options.repeat > 1) {
    Launch(d_gray.data, d_edges.data, width, height, options);
    CudaCheck(cudaDeviceSynchronize(), "warmup");
  }
  timer.Start();
  for (int i = 0; i < options.repeat; ++i) {
    Launch(d_gray.data, d_edges.data, width, height, options);
  }
  times.kernel = timer.Stop() / options.repeat;

  timer.Start();
  CudaCheck(cudaMemcpy(h_edges, d_edges.data, size, cudaMemcpyDeviceToHost),
            "D2H");
  times.d2h = timer.Stop();
  return times;
}
