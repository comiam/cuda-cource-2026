#ifndef LAB4_CUDA_CHECK_H
#define LAB4_CUDA_CHECK_H

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <stdexcept>
#include <string>

namespace lab4 {

inline void CheckCuda(cudaError_t status, const char *expression,
                      const char *file, int line) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(file) + ":" + std::to_string(line) +
                             ": " + expression + ": " +
                             cudaGetErrorString(status));
  }
}

inline void CheckCublas(cublasStatus_t status, const char *expression,
                        const char *file, int line) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(file) + ":" + std::to_string(line) +
                             ": " + expression + ": cuBLAS status " +
                             std::to_string(static_cast<int>(status)));
  }
}

inline void CheckCudnn(cudnnStatus_t status, const char *expression,
                       const char *file, int line) {
  if (status != CUDNN_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(file) + ":" + std::to_string(line) +
                             ": " + expression + ": " +
                             cudnnGetErrorString(status));
  }
}

}  // namespace lab4

#define CUDA_CHECK(expression) \
  ::lab4::CheckCuda((expression), #expression, __FILE__, __LINE__)
#define CUBLAS_CHECK(expression) \
  ::lab4::CheckCublas((expression), #expression, __FILE__, __LINE__)
#define CUDNN_CHECK(expression) \
  ::lab4::CheckCudnn((expression), #expression, __FILE__, __LINE__)

#endif  // LAB4_CUDA_CHECK_H
