/**
 * @file cuda_utils.h
 * @brief Error checks for CUDA, cuBLAS and cuDNN, a device float buffer and
 * an event timer.
 */

#ifndef LAB4_UTILS_CUDA_UTILS_H
#define LAB4_UTILS_CUDA_UTILS_H

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <cstddef>
#include <vector>

namespace lab4 {

/** Each check throws RuntimeFailure naming the failed call and its location. */
void CheckCuda(cudaError_t err, const char* call, const char* file, int line);
void CheckCublas(cublasStatus_t status, const char* call, const char* file,
                 int line);
void CheckCudnn(cudnnStatus_t status, const char* call, const char* file,
                int line);

}  // namespace lab4

#define CUDA_CHECK(call) lab4::CheckCuda((call), #call, __FILE__, __LINE__)
#define CUBLAS_CHECK(call) lab4::CheckCublas((call), #call, __FILE__, __LINE__)
#define CUDNN_CHECK(call) lab4::CheckCudnn((call), #call, __FILE__, __LINE__)

namespace lab4 {

/** Owns a device array of floats. Not copyable. */
class DeviceFloats {
 public:
  explicit DeviceFloats(std::size_t count) : count_(count) {
    CUDA_CHECK(cudaMalloc(&ptr_, count * sizeof(float)));
  }
  ~DeviceFloats() { cudaFree(ptr_); }

  DeviceFloats(const DeviceFloats&) = delete;
  DeviceFloats& operator=(const DeviceFloats&) = delete;

  float* Get() const { return ptr_; }
  std::size_t Count() const { return count_; }

  /**
   * Copies host.size() floats to the start of the buffer, in order with the
   * other work of the stream. Pageable memory is staged before the call
   * returns, so the host vector may go away right after.
   */
  void CopyFromHost(const std::vector<float>& host, cudaStream_t stream) {
    CUDA_CHECK(cudaMemcpyAsync(ptr_, host.data(), host.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
  }

  /** Waits for the stream and copies the first count floats back. */
  std::vector<float> CopyToHost(std::size_t count, cudaStream_t stream) const {
    std::vector<float> host(count);
    CUDA_CHECK(cudaMemcpyAsync(host.data(), ptr_, count * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return host;
  }

 private:
  float* ptr_ = nullptr;
  std::size_t count_ = 0;
};

/** Pair of CUDA events recorded on one stream. */
class GpuTimer {
 public:
  explicit GpuTimer(cudaStream_t stream = nullptr) : stream_(stream) {
    CUDA_CHECK(cudaEventCreate(&start_));
    CUDA_CHECK(cudaEventCreate(&stop_));
  }
  ~GpuTimer() {
    cudaEventDestroy(start_);
    cudaEventDestroy(stop_);
  }

  GpuTimer(const GpuTimer&) = delete;
  GpuTimer& operator=(const GpuTimer&) = delete;

  void Start() { CUDA_CHECK(cudaEventRecord(start_, stream_)); }

  /** Records the stop event, waits for it and returns the interval in ms. */
  float StopMs() {
    CUDA_CHECK(cudaEventRecord(stop_, stream_));
    CUDA_CHECK(cudaEventSynchronize(stop_));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
    return ms;
  }

 private:
  cudaStream_t stream_ = nullptr;
  cudaEvent_t start_ = nullptr;
  cudaEvent_t stop_ = nullptr;
};

}  // namespace lab4

#endif  // LAB4_UTILS_CUDA_UTILS_H
