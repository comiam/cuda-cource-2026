#pragma once

#include <array>
#include <memory>
#include <vector>

namespace lab5 {
struct Metrics {
  double loss = 0;
  int correct = 0;
};
struct Profile {
  std::array<double, 4> ms{};
  size_t peak_device_bytes = 0;
};
class Model {
 public:
  Model(int batch, unsigned seed, bool fused = true);
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;
  Metrics Run(const float* x, const int* labels, int n, bool train, float lr,
              std::vector<int>* predictions = nullptr,
              Profile* profile = nullptr);
  std::vector<float> Weights() const;
  std::vector<float> Gradients() const;
  std::vector<float> Output(int layer, int n) const;
  void SetWeights(const std::vector<float>& weights);
  size_t ParameterCount() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace lab5
