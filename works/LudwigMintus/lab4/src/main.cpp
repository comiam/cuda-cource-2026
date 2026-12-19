#include <charconv>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

#include "network.h"

namespace {

namespace fs = std::filesystem;
constexpr std::array<char, 8> checkpoint_magic{'C', 'U', 'D', 'A',
                                               'M', 'L', 'P', '1'};

struct Options {
  fs::path input;
  fs::path output;
  std::string mode = "eval";
  Settings settings;
};

bool PositiveInt(const std::string& value, int& number) {
  const auto* end = value.data() + value.size();
  const auto parsed = std::from_chars(value.data(), end, number);
  return parsed.ec == std::errc{} && parsed.ptr == end && number > 0;
}

bool ReadOptions(int argc, char** argv, Options& options) {
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string flag = argv[i];
    const std::string value = argv[i + 1];
    if (flag == "--input") {
      options.input = value;
    } else if (flag == "--output") {
      options.output = value;
    } else if (flag == "--mode") {
      options.mode = value;
    } else if (flag == "--batch" &&
               PositiveInt(value, options.settings.batch)) {
      continue;
    } else if (flag == "--epochs" &&
               PositiveInt(value, options.settings.epochs)) {
      continue;
    } else {
      return false;
    }
  }
  return argc % 2 == 1 && !options.input.empty() && !options.output.empty() &&
         (options.mode == "train" || options.mode == "eval");
}

bool ReadFloat(std::istream& line, float& value) {
  std::string token;
  if (!(line >> token)) {
    return false;
  }
  char* end = nullptr;
  value = std::strtof(token.c_str(), &end);
  return end == token.c_str() + token.size() && std::isfinite(value);
}

std::vector<Point> ReadPoints(const fs::path& path, bool train) {
  std::ifstream file(path);
  std::vector<Point> points;
  for (std::string row; std::getline(file, row);) {
    std::istringstream line(row);
    line >> std::ws;
    if (line.eof()) {
      continue;
    }
    Point point{};
    if (!ReadFloat(line, point.x) || (train && !ReadFloat(line, point.y))) {
      throw std::invalid_argument("Invalid point in " + path.string());
    }
    line >> std::ws;
    if (!line.eof()) {
      throw std::invalid_argument("Unexpected value in " + path.string());
    }
    points.push_back(point);
  }
  if (file.bad() || points.empty() ||
      points.size() > std::numeric_limits<int>::max() / hidden_size) {
    throw std::invalid_argument("Invalid input " + path.string());
  }
  return points;
}

Weights ReadWeights(const fs::path& path) {
  std::ifstream file(path, std::ios::binary);
  std::array<char, checkpoint_magic.size()> magic;
  Weights weights;
  if (!file.read(magic.data(), magic.size()) || magic != checkpoint_magic ||
      !file.read(reinterpret_cast<char*>(weights.data()), sizeof(weights)) ||
      file.peek() != std::char_traits<char>::eof() || file.bad()) {
    throw std::invalid_argument("Invalid checkpoint " + path.string());
  }
  for (float value : weights) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument("Nonfinite checkpoint value");
    }
  }
  return weights;
}

void SaveWeights(const fs::path& path, const Weights& weights) {
  for (float value : weights) {
    if (!std::isfinite(value)) {
      throw std::runtime_error("Training produced nonfinite parameters");
    }
  }
  std::ofstream file(path, std::ios::binary);
  file.write(checkpoint_magic.data(), checkpoint_magic.size());
  file.write(reinterpret_cast<const char*>(weights.data()), sizeof(weights));
  file.close();
  if (!file) {
    throw std::runtime_error("Cannot write checkpoint " + path.string());
  }
}

void SavePredictions(const fs::path& path,
                     const std::vector<float>& predictions) {
  for (float value : predictions) {
    if (!std::isfinite(value)) {
      throw std::runtime_error("Inference produced a nonfinite prediction");
    }
  }
  std::ofstream file(path);
  file << std::setprecision(9);
  for (float value : predictions) {
    file << value << '\n';
  }
  file.close();
  if (!file) {
    throw std::runtime_error("Cannot write predictions " + path.string());
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--help") {
    std::cout
        << "Usage: submission --input FILE --output FILE [--mode train|eval]\n"
        << "  [--batch N] [--epochs N]\n"
        << "Train reads x y per line and saves weights to --output.\n"
        << "Eval (default) reads x per line and loads model.ckpt next to "
           "the input.\n"
        << "Eval writes one prediction per line in input order.\n"
        << "Defaults: --batch 32, --epochs 800 (training only).\n";
    return 0;
  }
  Options options;
  if (!ReadOptions(argc, argv, options)) {
    std::cerr << "Invalid arguments. See --help.\n";
    return 2;
  }
  try {
    const bool train = options.mode == "train";
    auto points = ReadPoints(options.input, train);
    const fs::path checkpoint = options.input.parent_path() / "model.ckpt";
    std::error_code error;
    if (fs::equivalent(options.input, options.output, error) ||
        (!train && fs::equivalent(checkpoint, options.output, error))) {
      throw std::runtime_error("Output aliases the input or checkpoint");
    }
    if (train) {
      SaveWeights(options.output, Train(std::move(points), options.settings));
    } else {
      SavePredictions(options.output, Predict(points, ReadWeights(checkpoint),
                                              options.settings.batch));
    }
  } catch (const std::invalid_argument& error) {
    std::cerr << error.what() << '\n';
    return 2;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
