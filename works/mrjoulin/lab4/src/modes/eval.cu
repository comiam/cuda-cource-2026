/**
 * @file eval.cu
 * @brief Input scaling and prediction with a trained checkpoint.
 */

#include "modes/eval.h"

// CUDA runtime, standard library and the remaining project headers.
#include <cuda_runtime.h>

#include <algorithm>

#include "kernels/mlp.h"
#include "utils/cuda_utils.h"

namespace lab4 {

std::vector<float> Normalize(const std::vector<float>& x, float mean,
                             float scale) {
  std::vector<float> out(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    out[i] = (x[i] - mean) / scale;
  }
  return out;
}

std::vector<float> Predict(const Checkpoint& checkpoint,
                           const std::vector<float>& x) {
  const int n = static_cast<int>(x.size());
  Mlp mlp(std::min(n, eval_chunk));
  const cudaStream_t stream = mlp.Stream();
  mlp.SetParams(checkpoint.params);
  DeviceFloats d_x(n);
  d_x.CopyFromHost(Normalize(x, checkpoint.x_mean, checkpoint.x_scale), stream);
  std::vector<float> pred(n);
  for (int offset = 0; offset < n; offset += mlp.Capacity()) {
    const int rows = std::min(mlp.Capacity(), n - offset);
    mlp.Forward(d_x.Get() + offset, rows);
    CUDA_CHECK(cudaMemcpyAsync(&pred[offset], mlp.Prediction(),
                               rows * sizeof(float), cudaMemcpyDeviceToHost,
                               stream));
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return pred;
}

}  // namespace lab4
