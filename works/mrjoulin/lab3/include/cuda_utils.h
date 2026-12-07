/**
 * @file cuda_utils.h
 * @brief CUDA error check, device byte buffer and event timer.
 */

#ifndef LAB3_CUDA_UTILS_H
#define LAB3_CUDA_UTILS_H

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace lab3 {

/** Throws RuntimeFailure naming the failed call and its location. */
void CheckCuda(cudaError_t err, const char* call, const char* file, int line);

}  // namespace lab3

#define CUDA_CHECK(call) lab3::CheckCuda((call), #call, __FILE__, __LINE__)

namespace lab3 {

/** Owns a device allocation of bytes. Not copyable. */
class DeviceBytes {
 public:
  explicit DeviceBytes(std::size_t size) : size_(size) {
    CUDA_CHECK(cudaMalloc(&ptr_, size));
  }
  ~DeviceBytes() { cudaFree(ptr_); }

  DeviceBytes(const DeviceBytes&) = delete;
  DeviceBytes& operator=(const DeviceBytes&) = delete;

  std::uint8_t* Get() const { return ptr_; }

  /** Copies the whole host vector in. Its size must match the buffer. */
  void CopyFromHost(const std::vector<std::uint8_t>& host) {
    CUDA_CHECK(cudaMemcpy(ptr_, host.data(), size_, cudaMemcpyHostToDevice));
  }

  std::vector<std::uint8_t> CopyToHost() const {
    std::vector<std::uint8_t> host(size_);
    CUDA_CHECK(cudaMemcpy(host.data(), ptr_, size_, cudaMemcpyDeviceToHost));
    return host;
  }

 private:
  std::uint8_t* ptr_ = nullptr;
  std::size_t size_ = 0;
};

/** Pair of CUDA events on the default stream. */
class GpuTimer {
 public:
  GpuTimer() {
    CUDA_CHECK(cudaEventCreate(&start_));
    CUDA_CHECK(cudaEventCreate(&stop_));
  }
  ~GpuTimer() {
    cudaEventDestroy(start_);
    cudaEventDestroy(stop_);
  }

  GpuTimer(const GpuTimer&) = delete;
  GpuTimer& operator=(const GpuTimer&) = delete;

  void Start() { CUDA_CHECK(cudaEventRecord(start_)); }

  /** Records the stop event, waits for it and returns the interval in ms. */
  float StopMs() {
    CUDA_CHECK(cudaEventRecord(stop_));
    CUDA_CHECK(cudaEventSynchronize(stop_));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
    return ms;
  }

 private:
  cudaEvent_t start_ = nullptr;
  cudaEvent_t stop_ = nullptr;
};

}  // namespace lab3

#endif  // LAB3_CUDA_UTILS_H
