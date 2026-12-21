#include <thrust/execution_policy.h>
#include <thrust/reduce.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "model.h"
#include "operations.h"

float ReadScalar(const float *d_values) {
  float h_result;
  CudaCheck(
      cudaMemcpy(&h_result, d_values, sizeof(float), cudaMemcpyDeviceToHost),
      "read scalar");
  return h_result;
}

void Check(int n) {
  std::mt19937 gen(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> h_prediction(n), h_target(n), h_grad_y(n), h_errors(n);
  double mse = 0.0;
  for (int i = 0; i < n; ++i) {
    h_prediction[i] = dist(gen);
    h_target[i] = dist(gen);
    double diff = static_cast<double>(h_prediction[i]) - h_target[i];
    mse += diff * diff;
  }
  mse /= n;

  DeviceMemory d_prediction(n), d_target(n), d_errors(n), d_grad_y(n),
      d_loss(1);
  DeviceMemory d_partial((n + reduce_threads - 1) / reduce_threads);
  int bytes = n * sizeof(float);
  CudaCheck(cudaMemcpy(d_prediction.data, h_prediction.data(), bytes,
                       cudaMemcpyHostToDevice),
            "copy predictions");
  CudaCheck(
      cudaMemcpy(d_target.data, h_target.data(), bytes, cudaMemcpyHostToDevice),
      "copy targets");

  // Test the reduction independently on signed inputs.
  ReduceMean(d_prediction.data, d_partial.data, d_loss.data, n);
  double mean = thrust::reduce(thrust::device, d_prediction.data,
                               d_prediction.data + n, 0.0) /
                n;
  double reduce_error = std::abs(ReadScalar(d_loss.data) - mean);

  ComputeMse(d_prediction.data, d_target.data, d_errors.data, d_grad_y.data,
             d_partial.data, d_loss.data, n);
  double mse_error = std::abs(ReadScalar(d_loss.data) - mse);
  CudaCheck(
      cudaMemcpy(h_grad_y.data(), d_grad_y.data, bytes, cudaMemcpyDeviceToHost),
      "read gradients");
  CudaCheck(
      cudaMemcpy(h_errors.data(), d_errors.data, bytes, cudaMemcpyDeviceToHost),
      "read squares");
  double grad_error = 0.0;
  for (int i = 0; i < n; ++i) {
    double diff = static_cast<double>(h_prediction[i]) - h_target[i];
    double error = std::abs(h_grad_y[i] - 2.0 * diff / n);
    if (!(error <= 1e-6 / n && std::abs(h_errors[i] - diff * diff) <= 1e-6)) {
      throw std::runtime_error("MSE map mismatch");
    }
    grad_error = std::max(grad_error, error);
  }
  std::printf("n=%d mean=%g mse=%g max_grad=%g\n", n, reduce_error, mse_error,
              grad_error);
  if (!(reduce_error <= 1e-6 && mse_error <= 1e-6)) {
    throw std::runtime_error("Reduction mismatch");
  }
}

int main() {
  for (int n : {1, 19, 255, 256, 257, 600, 65537, 1000000}) {
    Check(n);
  }
}
