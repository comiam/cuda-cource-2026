#ifndef LAB4_NETWORK_H
#define LAB4_NETWORK_H

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <cstdint>
#include <vector>

namespace lab4 {

constexpr int hidden_units = 16;
constexpr int parameter_count = 49;
constexpr int w1_offset = 0;
constexpr int b1_offset = 16;
constexpr int w2_offset = 32;
constexpr int b2_offset = 48;

struct BatchResult {
  float loss = 0.0f;
  std::vector<float> hidden;
  std::vector<float> prediction;
  std::vector<float> gradient;
};

class Network {
 public:
  Network(int capacity, std::uint32_t seed, bool fused_reduction = true);
  ~Network();

  Network(const Network &) = delete;
  Network &operator=(const Network &) = delete;

  int Capacity() const { return capacity_; }
  std::vector<float> Parameters() const;
  void SetParameters(const std::vector<float> &values);

  std::vector<float> Predict(const std::vector<float> &input);
  float EvaluateLoss(const std::vector<float> &input,
                     const std::vector<float> &target);
  BatchResult InspectBatch(const std::vector<float> &input,
                           const std::vector<float> &target);
  void TrainBatch(const std::vector<float> &input,
                  const std::vector<float> &target, float learning_rate);

 private:
  void RunBatch(const std::vector<float> &input,
                const std::vector<float> &target, bool update,
                float learning_rate, BatchResult *result);
  void ForwardDevice(int count);
  void BackwardDevice(int count);
  void Allocate();
  void Release();

  int capacity_ = 0;
  int partial_capacity_ = 0;
  bool fused_reduction_ = true;

  cublasHandle_t blas_ = nullptr;
  cudnnHandle_t dnn_ = nullptr;
  cudnnTensorDescriptor_t hidden_desc_ = nullptr;
  cudnnActivationDescriptor_t activation_desc_ = nullptr;

  float *params_ = nullptr;
  float *grads_ = nullptr;
  float *input_ = nullptr;
  float *target_ = nullptr;
  float *preactivation_ = nullptr;
  float *hidden_ = nullptr;
  float *hidden_grad_ = nullptr;
  float *preactivation_grad_ = nullptr;
  float *prediction_ = nullptr;
  float *prediction_grad_ = nullptr;
  float *squared_error_ = nullptr;
  float *ones_ = nullptr;
  float *partial_ = nullptr;
  float *pair_partial_ = nullptr;
  float *loss_ = nullptr;
};

}  // namespace lab4

#endif  // LAB4_NETWORK_H
