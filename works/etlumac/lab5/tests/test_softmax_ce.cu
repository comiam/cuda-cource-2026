// Проверка softmax + cross-entropy: forward (вероятности и per-sample loss)
// против CPU-эталона, backward — конечными разностями по dL/dlogits, где
// L = среднее per_sample_loss по батчу (то есть тот самый скаляр, который
// Model::ComputeLoss отдаёт наружу).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "kernels.h"

namespace {

constexpr int n_rows = 5;
constexpr int classes = 10;
constexpr float finite_diff_h = 1e-3f;
constexpr float tolerance = 2e-2f;

void CpuForward(const std::vector<float>& logits,
                const std::vector<int>& labels, std::vector<float>* probs,
                std::vector<float>* per_sample_loss) {
  probs->resize(logits.size());
  per_sample_loss->resize(n_rows);
  for (int row = 0; row < n_rows; ++row) {
    const float* lr = logits.data() + row * classes;
    float row_max = lr[0];
    for (int j = 1; j < classes; ++j) row_max = std::max(row_max, lr[j]);
    float sum = 0.0f;
    for (int j = 0; j < classes; ++j) sum += std::exp(lr[j] - row_max);
    float log_sum_exp = std::log(sum);
    for (int j = 0; j < classes; ++j) {
      (*probs)[row * classes + j] = std::exp(lr[j] - row_max - log_sum_exp);
    }
    (*per_sample_loss)[row] = log_sum_exp - (lr[labels[row]] - row_max);
  }
}

float MeanLoss(const std::vector<float>& logits,
               const std::vector<int>& labels) {
  std::vector<float> probs, per_sample_loss;
  CpuForward(logits, labels, &probs, &per_sample_loss);
  float total = 0.0f;
  for (float v : per_sample_loss) total += v;
  return total / n_rows;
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
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
  std::uniform_int_distribution<int> label_dist(0, classes - 1);

  std::vector<float> h_logits(n_rows * classes);
  std::vector<int> h_labels(n_rows);
  for (float& v : h_logits) v = dist(rng);
  for (int& v : h_labels) v = label_dist(rng);

  float* d_logits = nullptr;
  int* d_labels = nullptr;
  float* d_probs = nullptr;
  float* d_per_sample_loss = nullptr;
  float* d_dlogits = nullptr;
  CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_labels, h_labels.size() * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_probs, h_logits.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_per_sample_loss, n_rows * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_dlogits, h_logits.size() * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(),
                        h_logits.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_labels, h_labels.data(),
                        h_labels.size() * sizeof(int), cudaMemcpyHostToDevice));

  LaunchSoftmaxForward(d_logits, d_labels, d_probs, d_per_sample_loss, n_rows,
                       classes);

  std::vector<float> gpu_probs(h_logits.size()), gpu_loss(n_rows);
  CUDA_CHECK(cudaMemcpy(gpu_probs.data(), d_probs,
                        gpu_probs.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(gpu_loss.data(), d_per_sample_loss,
                        gpu_loss.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));

  std::vector<float> cpu_probs, cpu_loss;
  CpuForward(h_logits, h_labels, &cpu_probs, &cpu_loss);

  bool ok = true;
  for (std::size_t i = 0; i < cpu_probs.size(); ++i) {
    if (std::fabs(cpu_probs[i] - gpu_probs[i]) > 1e-5f) {
      std::printf("FAIL probs[%zu]: cpu=%.6f gpu=%.6f\n", i, cpu_probs[i],
                  gpu_probs[i]);
      ok = false;
    }
  }
  for (int row = 0; row < n_rows; ++row) {
    if (std::fabs(cpu_loss[row] - gpu_loss[row]) > 1e-4f) {
      std::printf("FAIL loss[%d]: cpu=%.6f gpu=%.6f\n", row, cpu_loss[row],
                  gpu_loss[row]);
      ok = false;
    }
  }
  // Вероятности одного ряда обязаны суммироваться в 1 — простая и дешёвая
  // дополнительная проверка устойчивости softmax.
  for (int row = 0; row < n_rows; ++row) {
    float sum = 0.0f;
    for (int j = 0; j < classes; ++j) sum += gpu_probs[row * classes + j];
    if (std::fabs(sum - 1.0f) > 1e-4f) {
      std::printf("FAIL sum(probs[%d])=%.6f, ожидалось 1.0\n", row, sum);
      ok = false;
    }
  }
  if (ok) std::printf("PASS forward: softmax+CE совпадает с CPU-эталоном\n");

  LaunchSoftmaxCeBackward(d_probs, d_labels, d_dlogits, n_rows, classes);
  std::vector<float> gpu_dlogits(h_logits.size());
  CUDA_CHECK(cudaMemcpy(gpu_dlogits.data(), d_dlogits,
                        gpu_dlogits.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));

  int check_indices[] = {0, 5, classes + 1, classes * 2,
                         static_cast<int>(h_logits.size()) - 1};
  for (int idx : check_indices) {
    std::vector<float> logits_plus = h_logits, logits_minus = h_logits;
    logits_plus[idx] += finite_diff_h;
    logits_minus[idx] -= finite_diff_h;
    float fd =
        (MeanLoss(logits_plus, h_labels) - MeanLoss(logits_minus, h_labels)) /
        (2.0f * finite_diff_h);
    char label[64];
    std::snprintf(label, sizeof(label), "dL/dlogits[%d]", idx);
    ok &= CheckClose(gpu_dlogits[idx], fd, tolerance, label);
  }
  if (ok) std::printf("PASS backward: совпадает с конечными разностями\n");

  // --- argmax (Model::Predict) ---
  //
  // n_rows здесь (5) специально не кратно размеру блока (threads_per_block
  // в kernels.cu, 256) — так же, как любой батч CIFAR-100, кроме редкого
  // совпадения. Раньше ArgmaxKernel не проверял row < n_rows, поэтому
  // "лишние" потоки последнего блока писали в predictions за пределами
  // переданного n_rows (и в реальном запуске — за пределами всего буфера).
  // Проверяем это явно: заводим буфер на целый блок потоков, заполняем его
  // меткой-часовым, и после LaunchArgmax требуем, чтобы всё за пределами
  // n_rows осталось нетронутым.
  {
    constexpr int padded_rows = 256;
    constexpr int sentinel = -777;
    int* d_predictions_padded = nullptr;
    CUDA_CHECK(cudaMalloc(&d_predictions_padded, padded_rows * sizeof(int)));
    std::vector<int> h_sentinel(padded_rows, sentinel);
    CUDA_CHECK(cudaMemcpy(d_predictions_padded, h_sentinel.data(),
                          padded_rows * sizeof(int), cudaMemcpyHostToDevice));

    LaunchArgmax(d_logits, d_predictions_padded, n_rows, classes);

    std::vector<int> h_predictions_padded(padded_rows);
    CUDA_CHECK(cudaMemcpy(h_predictions_padded.data(), d_predictions_padded,
                          padded_rows * sizeof(int), cudaMemcpyDeviceToHost));

    bool argmax_ok = true;
    for (int row = 0; row < n_rows; ++row) {
      int expected = 0;
      float best = h_logits[row * classes];
      for (int j = 1; j < classes; ++j) {
        if (h_logits[row * classes + j] > best) {
          best = h_logits[row * classes + j];
          expected = j;
        }
      }
      if (h_predictions_padded[row] != expected) {
        std::printf("FAIL argmax[%d]: ожидалось %d, получено %d\n", row,
                    expected, h_predictions_padded[row]);
        argmax_ok = false;
      }
    }
    for (int row = n_rows; row < padded_rows; ++row) {
      if (h_predictions_padded[row] != sentinel) {
        std::printf(
            "FAIL argmax: запись затронула индекс %d >= n_rows=%d (значение %d "
            "вместо нетронутого часового %d) — регрессия на отсутствие "
            "проверки границ в ArgmaxKernel\n",
            row, n_rows, h_predictions_padded[row], sentinel);
        argmax_ok = false;
        break;
      }
    }
    if (argmax_ok) {
      std::printf(
          "PASS argmax: совпадает с CPU-эталоном и не пишет за пределы "
          "n_rows\n");
    }
    ok &= argmax_ok;
    cudaFree(d_predictions_padded);
  }

  cudaFree(d_logits);
  cudaFree(d_labels);
  cudaFree(d_probs);
  cudaFree(d_per_sample_loss);
  cudaFree(d_dlogits);

  return ok ? 0 : 1;
}