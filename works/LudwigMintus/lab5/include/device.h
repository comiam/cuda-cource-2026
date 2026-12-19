#ifndef CUDA_LAB5_DEVICE_H_
#define CUDA_LAB5_DEVICE_H_

#include <cuda_runtime.h>
#include <cudnn.h>

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

inline void Cuda(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA: ") +
                             cudaGetErrorString(status));
  }
}

inline void Dnn(cudnnStatus_t status) {
  if (status != CUDNN_STATUS_SUCCESS) {
    throw std::runtime_error(std::string("cuDNN: ") +
                             cudnnGetErrorString(status));
  }
}

template <class T>
auto Device(std::size_t count) {
  T* pointer = nullptr;
  Cuda(cudaMalloc(&pointer, count * sizeof(T)));
  return std::unique_ptr<T, decltype(&cudaFree)>(pointer, cudaFree);
}

template <class T>
void Upload(T* gpu, const T* cpu, std::size_t count) {
  Cuda(cudaMemcpy(gpu, cpu, count * sizeof(T), cudaMemcpyHostToDevice));
}

template <class T>
void Download(T* cpu, const T* gpu, std::size_t count) {
  Cuda(cudaMemcpy(cpu, gpu, count * sizeof(T), cudaMemcpyDeviceToHost));
}

template <class Handle, class Create, class Destroy>
auto MakeHandle(Create create, Destroy destroy) {
  Handle handle = nullptr;
  Dnn(create(&handle));
  return std::unique_ptr<std::remove_pointer_t<Handle>, Destroy>(handle,
                                                                 destroy);
}

#endif  // CUDA_LAB5_DEVICE_H_
