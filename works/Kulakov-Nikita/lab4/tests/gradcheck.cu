#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "data_io.h"
#include "network.h"

namespace {

void WriteVector(std::ofstream &file, const std::string &name,
                 const std::vector<float> &values) {
  file << name;
  for (float value : values) {
    file << ' ' << value;
  }
  file << '\n';
}

void CheckOutputBias(bool fused) {
  const int count = 257;
  const float bias = 0.375f;
  const float learning_rate = 0.1f;
  lab4::Network network(count, 2026, fused);
  std::vector<float> parameters(lab4::parameter_count, 0.0f);
  parameters[lab4::b2_offset] = bias;
  network.SetParameters(parameters);
  const std::vector<float> input(count, 0.75f);
  const std::vector<float> target(count, 0.0f);
  const auto result = network.InspectBatch(input, target);
  for (float value : result.prediction) {
    if (!std::isfinite(value) || std::abs(value - bias) > 1.0e-6f) {
      throw std::runtime_error("output bias forward regression");
    }
  }
  if (!std::isfinite(result.loss) ||
      std::abs(result.loss - bias * bias) > 1.0e-6f) {
    throw std::runtime_error("output bias loss regression");
  }
  const float gradient = result.gradient[lab4::b2_offset];
  if (!std::isfinite(gradient) || std::abs(gradient - 2.0f * bias) > 1.0e-6f) {
    throw std::runtime_error("output bias gradient regression");
  }
  network.TrainBatch(input, target, learning_rate);
  const float expected = bias - learning_rate * 2.0f * bias;
  const auto after = network.Predict({-1.0f, 0.0f, 1.0f});
  for (float value : after) {
    if (!std::isfinite(value) || std::abs(value - expected) > 1.0e-6f) {
      throw std::runtime_error("output bias SGD regression");
    }
  }
}

}  // namespace

int main(int argc, char **argv) {
  try {
    if (argc < 3 || argc > 6) {
      std::cerr << "usage: gradcheck batch.txt dump.txt [seed] [lr] [step]\n";
      return 2;
    }
    std::uint32_t seed =
        argc > 3 ? static_cast<std::uint32_t>(std::stoul(argv[3])) : 2026;
    float learning_rate = argc > 4 ? std::stof(argv[4]) : 0.1f;
    float step = argc > 5 ? std::stof(argv[5]) : 1.0e-2f;
    if (!std::isfinite(learning_rate) || learning_rate <= 0.0f ||
        !std::isfinite(step) || step <= 0.0f) {
      throw std::invalid_argument(
          "lr and finite-difference step must be positive");
    }

    CheckOutputBias(false);
    CheckOutputBias(true);
    std::cout << "output bias regression: both reductions passed\n";

    lab4::DataSet data = lab4::ReadPairs(argv[1]);
    lab4::Network network(static_cast<int>(data.x.size()), seed);
    std::vector<float> before = network.Parameters();
    lab4::BatchResult result = network.InspectBatch(data.x, data.y);

    std::vector<float> finite_difference(lab4::parameter_count);
    for (int i = 0; i < lab4::parameter_count; ++i) {
      std::vector<float> changed = before;
      changed[i] += step;
      network.SetParameters(changed);
      float plus = network.EvaluateLoss(data.x, data.y);
      changed[i] -= 2.0f * step;
      network.SetParameters(changed);
      float minus = network.EvaluateLoss(data.x, data.y);
      finite_difference[i] = (plus - minus) / (2.0f * step);
    }

    network.SetParameters(before);
    network.TrainBatch(data.x, data.y, learning_rate);
    std::vector<float> after = network.Parameters();

    std::ofstream dump(argv[2]);
    if (!dump) {
      throw std::runtime_error("cannot create dump file");
    }
    dump << std::setprecision(10);
    WriteVector(dump, "params_before", before);
    WriteVector(dump, "hidden", result.hidden);
    WriteVector(dump, "pred", result.prediction);
    dump << "loss " << result.loss << '\n';
    WriteVector(dump, "grad", result.gradient);
    WriteVector(dump, "fd_grad", finite_difference);
    WriteVector(dump, "params_after", after);
    std::cout << "gradient dump written: " << argv[2] << '\n';
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
