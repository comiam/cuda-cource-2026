// Автономная проверка LayerNorm: forward сверяем с CPU-эталоном поэлементно,
// backward — конечными разностями по dL/dx, dL/dgamma, dL/dbeta для
// нескольких случайных координат (вся матрица была бы избыточно медленной
// и не добавляет уверенности сверх выборки). Без фреймворка тестов — как
// test_reduce.cu в Lab 4: один main(), printf, exit code 0/1.

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "kernels.h"

namespace {

constexpr int n_rows = 4;
constexpr int features = 8;
constexpr float eps = 1e-5f;
constexpr float finite_diff_h = 1e-3f;
constexpr float tolerance =
    2e-2f;  // конечные разности на float - грубая оценка

void CpuForward(const std::vector<float>& x, const std::vector<float>& gamma,
                const std::vector<float>& beta, std::vector<float>* y) {
  y->resize(x.size());
  for (int row = 0; row < n_rows; ++row) {
    float mean = 0.0f;
    for (int j = 0; j < features; ++j) mean += x[row * features + j];
    mean /= features;
    float var = 0.0f;
    for (int j = 0; j < features; ++j) {
      float d = x[row * features + j] - mean;
      var += d * d;
    }
    var /= features;
    float rstd = 1.0f / std::sqrt(var + eps);
    for (int j = 0; j < features; ++j) {
      float xhat = (x[row * features + j] - mean) * rstd;
      (*y)[row * features + j] = gamma[j] * xhat + beta[j];
    }
  }
}

// L(x, gamma, beta) = sum(y .* dy) — скаляр, по которому и считаем
// конечные разности; dy фиксирован на всё время теста.
float Loss(const std::vector<float>& x, const std::vector<float>& gamma,
           const std::vector<float>& beta, const std::vector<float>& dy) {
  std::vector<float> y;
  CpuForward(x, gamma, beta, &y);
  float total = 0.0f;
  for (std::size_t i = 0; i < y.size(); ++i) total += y[i] * dy[i];
  return total;
}

bool CheckClose(float a, float b, float tol, const char* what) {
  if (std::fabs(a - b) > tol) {
    std::printf(
        "FAIL %s: analytic=%.6f, finite-diff=%.6f (|diff|=%.6f > %.6f)\n", what,
        a, b, std::fabs(a - b), tol);
    return false;
  }
  return true;
}

}  // namespace

int main() {
  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> h_x(n_rows * features), h_gamma(features),
      h_beta(features), h_dy(n_rows * features);
  for (float& v : h_x) v = dist(rng);
  for (float& v : h_gamma) v = 1.0f + 0.1f * dist(rng);
  for (float& v : h_beta) v = 0.1f * dist(rng);
  for (float& v : h_dy) v = dist(rng);

  // --- 1. forward: GPU против CPU-эталона ---
  float* d_x = nullptr;
  float* d_gamma = nullptr;
  float* d_beta = nullptr;
  float* d_y = nullptr;
  float* d_mean = nullptr;
  float* d_rstd = nullptr;
  CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_gamma, h_gamma.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_beta, h_beta.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_y, h_x.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_mean, n_rows * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_rstd, n_rows * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * sizeof(float),
                        cudaMemcpyHostToDevice));

  LaunchLayerNormForward(d_x, d_gamma, d_beta, d_y, d_mean, d_rstd, n_rows,
                         features, eps);

  std::vector<float> gpu_y(h_x.size());
  CUDA_CHECK(cudaMemcpy(gpu_y.data(), d_y, gpu_y.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));

  std::vector<float> cpu_y;
  CpuForward(h_x, h_gamma, h_beta, &cpu_y);

  bool ok = true;
  for (std::size_t i = 0; i < cpu_y.size(); ++i) {
    if (std::fabs(cpu_y[i] - gpu_y[i]) > 1e-4f) {
      std::printf("FAIL forward[%zu]: cpu=%.6f gpu=%.6f\n", i, cpu_y[i],
                  gpu_y[i]);
      ok = false;
    }
  }
  if (ok)
    std::printf("PASS forward: GPU совпадает с CPU-эталоном (атол 1e-4)\n");

  // --- 2. backward: конечные разности по паре координат x, gamma, beta ---
  float* d_dy = nullptr;
  float* d_dx = nullptr;
  float* d_dgamma = nullptr;
  float* d_dbeta = nullptr;
  CUDA_CHECK(cudaMalloc(&d_dy, h_dy.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_dx, h_x.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_dgamma, h_gamma.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_dbeta, h_beta.size() * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_dy, h_dy.data(), h_dy.size() * sizeof(float),
                        cudaMemcpyHostToDevice));

  LaunchLayerNormBackwardInput(d_dy, d_x, d_gamma, d_mean, d_rstd, d_dx, n_rows,
                               features);
  LaunchLayerNormBackwardParams(d_dy, d_x, d_mean, d_rstd, d_dgamma, d_dbeta,
                                n_rows, features);

  std::vector<float> gpu_dx(h_x.size()), gpu_dgamma(h_gamma.size()),
      gpu_dbeta(h_beta.size());
  CUDA_CHECK(cudaMemcpy(gpu_dx.data(), d_dx, gpu_dx.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(gpu_dgamma.data(), d_dgamma,
                        gpu_dgamma.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(gpu_dbeta.data(), d_dbeta,
                        gpu_dbeta.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));

  int check_indices[] = {0, 3, 7, features + 2, n_rows * features - 1};
  for (int idx : check_indices) {
    std::vector<float> x_plus = h_x, x_minus = h_x;
    x_plus[idx] += finite_diff_h;
    x_minus[idx] -= finite_diff_h;
    float fd = (Loss(x_plus, h_gamma, h_beta, h_dy) -
                Loss(x_minus, h_gamma, h_beta, h_dy)) /
               (2.0f * finite_diff_h);
    char label[64];
    std::snprintf(label, sizeof(label), "dL/dx[%d]", idx);
    ok &= CheckClose(gpu_dx[idx], fd, tolerance, label);
  }

  for (int j = 0; j < features; j += 3) {
    std::vector<float> g_plus = h_gamma, g_minus = h_gamma;
    g_plus[j] += finite_diff_h;
    g_minus[j] -= finite_diff_h;
    float fd =
        (Loss(h_x, g_plus, h_beta, h_dy) - Loss(h_x, g_minus, h_beta, h_dy)) /
        (2.0f * finite_diff_h);
    char label[64];
    std::snprintf(label, sizeof(label), "dL/dgamma[%d]", j);
    ok &= CheckClose(gpu_dgamma[j], fd, tolerance, label);

    std::vector<float> b_plus = h_beta, b_minus = h_beta;
    b_plus[j] += finite_diff_h;
    b_minus[j] -= finite_diff_h;
    fd =
        (Loss(h_x, h_gamma, b_plus, h_dy) - Loss(h_x, h_gamma, b_minus, h_dy)) /
        (2.0f * finite_diff_h);
    std::snprintf(label, sizeof(label), "dL/dbeta[%d]", j);
    ok &= CheckClose(gpu_dbeta[j], fd, tolerance, label);
  }

  if (ok) {
    std::printf(
        "PASS backward: все проверенные координаты совпали с конечными "
        "разностями\n");
  }

  cudaFree(d_x);
  cudaFree(d_gamma);
  cudaFree(d_beta);
  cudaFree(d_y);
  cudaFree(d_mean);
  cudaFree(d_rstd);
  cudaFree(d_dy);
  cudaFree(d_dx);
  cudaFree(d_dgamma);
  cudaFree(d_dbeta);

  return ok ? 0 : 1;
}