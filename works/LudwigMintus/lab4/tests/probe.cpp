#include <exception>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "network.h"

namespace {

template <class Range>
void Print(const Range& values) {
  for (float value : values) {
    std::cout << value << ' ';
  }
  std::cout << '\n';
}

int ProbeStep(int n) {
  Weights weights;
  float lr;
  std::cin >> lr;
  for (float& value : weights) {
    std::cin >> value;
  }
  std::vector<Point> points(n);
  for (auto& point : points) {
    std::cin >> point.x >> point.y;
  }
  if (!std::cin) {
    return 2;
  }
  const auto step = InspectStep(points, weights, lr);
  Print(step.predictions);
  std::cout << step.mse << '\n';
  Print(step.gradients);
  Print(step.updated);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::cout << std::setprecision(9);
    if (argc == 2 && std::string(argv[1]) == "initial") {
      Print(InitialWeights());
      return 0;
    }
    int n = 0;
    if (!(std::cin >> n) || n <= 0) {
      return 2;
    }
    if (argc == 2 && std::string(argv[1]) == "reduce") {
      std::vector<float> values(n);
      for (float& value : values) {
        std::cin >> value;
      }
      if (!std::cin) {
        return 2;
      }
      std::cout << CheckReduce(values) << '\n';
    } else {
      return ProbeStep(n);
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
