/**
 * @file cuda_utils.cpp
 * @brief CUDA error check.
 */

#include "cuda_utils.h"

// Standard library and project headers.
#include <string>

#include "errors.h"

namespace lab3 {

void CheckCuda(cudaError_t err, const char* call, const char* file, int line) {
  if (err != cudaSuccess) {
    throw RuntimeFailure(std::string("CUDA error in ") + call + " at " + file +
                         ":" + std::to_string(line) + ": " +
                         cudaGetErrorString(err));
  }
}

}  // namespace lab3
