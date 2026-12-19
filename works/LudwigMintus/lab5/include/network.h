#ifndef CUDA_LAB5_NETWORK_H_
#define CUDA_LAB5_NETWORK_H_

#include <array>
#include <vector>

constexpr int class_count = 100;
constexpr int image_elements = 3 * 32 * 32;
constexpr int feature_count = 128;

struct Record {
  unsigned char coarse;
  unsigned char fine;
  unsigned char pixels[image_elements];
};
static_assert(sizeof(Record) == 3074);

struct Spec {
  int channels;
  int side;
  int filters;
  int kernel;
  bool pool;
  bool relu;

  constexpr int WeightCount() const {
    return filters * channels * kernel * kernel;
  }
};

constexpr std::array<Spec, 8> layer_specs = {{
    {3, 32, 16, 3, true, true},
    {16, 16, 24, 3, true, true},
    {24, 8, 32, 3, false, true},
    {32, 8, 32, 3, false, true},
    {32, 8, 32, 3, true, true},
    {512, 1, feature_count, 1, false, false},
    {feature_count, 1, 96, 1, false, true},
    {96, 1, class_count, 1, false, false},
}};

constexpr int ParameterCount() {
  int count = 2 * feature_count;
  for (const Spec layer : layer_specs) {
    count += layer.WeightCount() + layer.filters;
  }
  return count;
}

struct Settings {
  int batch = 32;
  int epochs = 0;
};

struct CompactResult {
  std::vector<int> indices;
  float gpu_ms;
};

struct Evaluation {
  std::vector<int> predictions;
  CompactResult errors;
  double loss;
};

struct StepResult {
  std::vector<float> logits;
  std::vector<float> normalized;
  std::vector<float> gradient;
  double loss;
};

std::vector<float> InitialWeights();
std::vector<float> Train(const std::vector<Record>& data, Settings settings);
Evaluation Evaluate(const std::vector<Record>& data,
                    const std::vector<float>& weights, int batch);
StepResult InspectStep(const std::vector<Record>& data,
                       const std::vector<float>& weights);

#endif  // CUDA_LAB5_NETWORK_H_
