#ifndef CUDA_LAB4_NETWORK_H_
#define CUDA_LAB4_NETWORK_H_

#include <array>
#include <vector>

constexpr int hidden_size = 16;
constexpr float input_scale = 1.0f / 3.14159265358979323846f;
using Weights = std::array<float, 3 * hidden_size + 1>;

struct alignas(8) Point {
  float x;
  float y;
};

struct Settings {
  int batch = 32;
  int epochs = 800;
};

struct StepResult {
  std::vector<float> predictions;
  float mse;
  Weights gradients;
  Weights updated;
};

Weights InitialWeights();
Weights Train(std::vector<Point> points, Settings settings);
std::vector<float> Predict(const std::vector<Point>& points,
                           const Weights& weights, int batch);
StepResult InspectStep(const std::vector<Point>& points, const Weights& weights,
                       float lr);
float CheckReduce(const std::vector<float>& values);

#endif  // CUDA_LAB4_NETWORK_H_
