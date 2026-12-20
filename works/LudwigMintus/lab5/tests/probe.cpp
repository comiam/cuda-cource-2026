#include <algorithm>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "device.h"
#include "network.h"
#include "ops.h"

namespace {

template <class T>
std::vector<T> Read(int n) {
  std::vector<T> values(n);
  for (auto& value : values) {
    std::cin >> value;
  }
  if (!std::cin) {
    throw std::invalid_argument("Invalid probe input");
  }
  return values;
}

template <class T>
void Print(const std::vector<T>& values) {
  for (auto value : values) {
    std::cout << value << ' ';
  }
  std::cout << '\n';
}

template <class T>
auto ToDevice(const std::vector<T>& values) {
  auto buffer = Device<T>(std::max<std::size_t>(1, values.size()));
  if (!values.empty()) {
    Upload(buffer.get(), values.data(), values.size());
  }
  return buffer;
}

template <class T>
void PrintDevice(const T* values, int n) {
  std::vector<T> host(n);
  Download(host.data(), values, host.size());
  Print(host);
}

void NormProbe(int n) {
  const int count = n * feature_count;
  const auto x = ToDevice(Read<float>(count));
  const auto gamma = ToDevice(Read<float>(feature_count));
  const auto beta = ToDevice(Read<float>(feature_count));
  const auto dy = ToDevice(Read<float>(count));
  const auto y = Device<float>(count);
  const auto dx = Device<float>(count);
  const auto stats = Device<float>(2 * n);
  const auto dg = Device<float>(feature_count);
  const auto db = Device<float>(feature_count);
  LayerNorm(x.get(), gamma.get(), beta.get(), y.get(), stats.get(), n);
  LayerNormGrad(x.get(), gamma.get(), dy.get(), stats.get(), dx.get(), dg.get(),
                db.get(), n);
  PrintDevice(y.get(), count);
  PrintDevice(dx.get(), count);
  PrintDevice(dg.get(), feature_count);
  PrintDevice(db.get(), feature_count);
}

void LossProbe(int n) {
  const int count = n * class_count;
  const auto logits = ToDevice(Read<float>(count));
  const auto labels = ToDevice(Read<int>(n));
  const auto loss = Device<float>(n);
  const auto prediction = Device<int>(n);
  const auto dx = Device<float>(count);
  CrossEntropy(logits.get(), labels.get(), loss.get(), prediction.get(),
               dx.get(), n);
  PrintDevice(loss.get(), n);
  PrintDevice(prediction.get(), n);
  PrintDevice(dx.get(), count);
}

void ModelProbe(const char* path, int n) {
  std::ifstream file(path, std::ios::binary);
  std::vector<Record> data(n);
  if (!file.read(reinterpret_cast<char*>(data.data()),
                 data.size() * sizeof(Record))) {
    throw std::invalid_argument("Invalid probe dataset");
  }
  const auto result = InspectStep(data, Read<float>(ParameterCount()));
  Print(result.logits);
  Print(result.normalized);
  Print(result.gradient);
  std::cout << result.loss << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    return 2;
  }
  std::cout << std::setprecision(9);
  try {
    const std::string mode = argv[1];
    if (mode == "initial") {
      Print(InitialWeights());
      return 0;
    }
    int n = 0;
    if (!(std::cin >> n) || n < 0) {
      return 2;
    }
    if (mode == "scan") {
      const auto mask = ToDevice(Read<int>(n));
      const auto result = Compact(mask.get(), n);
      std::cout << result.indices.size() << '\n';
      Print(result.indices);
    } else if (mode == "norm" && n > 0) {
      NormProbe(n);
    } else if (mode == "loss" && n > 0) {
      LossProbe(n);
    } else if (mode == "model" && n > 0 && argc == 3) {
      ModelProbe(argv[2], n);
    } else {
      return 2;
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
