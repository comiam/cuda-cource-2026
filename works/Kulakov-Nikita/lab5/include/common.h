#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace lab5 {
inline void CheckCuda(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
}
inline void CheckDnn(cudnnStatus_t status) {
  if (status != CUDNN_STATUS_SUCCESS) {
    throw std::runtime_error(cudnnGetErrorString(status));
  }
}
inline void CheckBlas(cublasStatus_t status) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("cuBLAS status " + std::to_string(status));
  }
}
inline void CheckLaunch() { CheckCuda(cudaGetLastError()); }
inline int Blocks(int count) { return (count + 127) / 128; }

template <typename T>
class Buffer {
 public:
  explicit Buffer(size_t count = 0) : count_(count) {
    if (count_) {
      CheckCuda(
          cudaMalloc(reinterpret_cast<void**>(&ptr_), count_ * sizeof(T)));
    }
  }
  ~Buffer() {
    if (ptr_) cudaFree(ptr_);
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& other) noexcept
      : count_(std::exchange(other.count_, 0)),
        ptr_(std::exchange(other.ptr_, nullptr)) {}
  Buffer& operator=(Buffer&& other) noexcept {
    if (this != &other) {
      if (ptr_) cudaFree(ptr_);
      count_ = std::exchange(other.count_, 0);
      ptr_ = std::exchange(other.ptr_, nullptr);
    }
    return *this;
  }
  T* data() const { return ptr_; }
  size_t size() const { return count_; }
  void Upload(const T* source, size_t count) const {
    CheckCuda(
        cudaMemcpy(ptr_, source, count * sizeof(T), cudaMemcpyHostToDevice));
  }
  void Download(T* destination, size_t count) const {
    CheckCuda(cudaMemcpy(destination, ptr_, count * sizeof(T),
                         cudaMemcpyDeviceToHost));
  }
  std::vector<T> Host() const {
    std::vector<T> result(count_);
    Download(result.data(), count_);
    return result;
  }
  void Zero() const { CheckCuda(cudaMemset(ptr_, 0, count_ * sizeof(T))); }

 private:
  size_t count_;
  T* ptr_ = nullptr;
};
}  // namespace lab5
