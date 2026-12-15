#include "data_io.h"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "network.h"

namespace lab4 {
namespace {

std::string LineError(const std::filesystem::path &path, int line,
                      const std::string &reason) {
  return path.string() + ": line " + std::to_string(line) + ": " + reason;
}

}  // namespace

DataSet ReadPairs(const std::filesystem::path &path) {
  std::ifstream file(path);
  if (!file) {
    throw std::invalid_argument("cannot open input file: " + path.string());
  }

  DataSet data;
  std::string line_text;
  int line = 0;
  while (std::getline(file, line_text)) {
    ++line;
    if (line_text.find_first_not_of(" \t\r") == std::string::npos) {
      continue;
    }
    std::istringstream row(line_text);
    float x = 0.0f;
    float y = 0.0f;
    std::string extra;
    if (!(row >> x >> y) || (row >> extra)) {
      throw std::invalid_argument(
          LineError(path, line, "expected two numbers"));
    }
    if (!std::isfinite(x) || !std::isfinite(y)) {
      throw std::invalid_argument(
          LineError(path, line, "values must be finite"));
    }
    data.x.push_back(x);
    data.y.push_back(y);
  }
  if (data.x.empty()) {
    throw std::invalid_argument("input file contains no samples: " +
                                path.string());
  }
  return data;
}

std::vector<float> ReadValues(const std::filesystem::path &path) {
  std::ifstream file(path);
  if (!file) {
    throw std::invalid_argument("cannot open input file: " + path.string());
  }

  std::vector<float> values;
  std::string line_text;
  int line = 0;
  while (std::getline(file, line_text)) {
    ++line;
    if (line_text.find_first_not_of(" \t\r") == std::string::npos) {
      continue;
    }
    std::istringstream row(line_text);
    float value = 0.0f;
    std::string extra;
    if (!(row >> value) || (row >> extra)) {
      throw std::invalid_argument(LineError(path, line, "expected one number"));
    }
    if (!std::isfinite(value)) {
      throw std::invalid_argument(
          LineError(path, line, "value must be finite"));
    }
    values.push_back(value);
  }
  if (values.empty()) {
    throw std::invalid_argument("input file contains no values: " +
                                path.string());
  }
  return values;
}

void WriteValues(const std::filesystem::path &path,
                 const std::vector<float> &values) {
  std::ofstream file(path);
  if (!file) {
    throw std::runtime_error("cannot open output file: " + path.string());
  }
  file << std::setprecision(9);
  for (float value : values) {
    file << value << '\n';
  }
  if (!file) {
    throw std::runtime_error("failed to write output file: " + path.string());
  }
}

void SaveCheckpoint(const std::filesystem::path &path,
                    const std::vector<float> &parameters, std::uint32_t seed) {
  if (parameters.size() != parameter_count) {
    throw std::invalid_argument("cannot save an incomplete parameter array");
  }
  std::ofstream file(path);
  if (!file) {
    throw std::runtime_error("cannot open checkpoint for writing: " +
                             path.string());
  }
  file << "LAB4_MLP 1\n";
  file << "hidden " << hidden_units << '\n';
  file << "seed " << seed << '\n';
  file << "params " << parameter_count << '\n';
  file << std::setprecision(9);
  for (float value : parameters) {
    file << value << '\n';
  }
  if (!file) {
    throw std::runtime_error("failed to write checkpoint: " + path.string());
  }
}

std::vector<float> LoadCheckpoint(const std::filesystem::path &path) {
  std::ifstream file(path);
  if (!file) {
    throw std::invalid_argument("cannot open checkpoint: " + path.string());
  }

  std::string key;
  int version = 0;
  int hidden = 0;
  int count = 0;
  std::uint32_t seed = 0;
  if (!(file >> key >> version) || key != "LAB4_MLP" || version != 1) {
    throw std::invalid_argument("invalid checkpoint header: " + path.string());
  }
  if (!(file >> key >> hidden) || key != "hidden" || hidden != hidden_units) {
    throw std::invalid_argument("invalid hidden layer in checkpoint");
  }
  if (!(file >> key >> seed) || key != "seed") {
    throw std::invalid_argument("invalid seed in checkpoint");
  }
  static_cast<void>(seed);
  if (!(file >> key >> count) || key != "params" || count != parameter_count) {
    throw std::invalid_argument("invalid parameter count in checkpoint");
  }

  std::vector<float> parameters(count);
  for (float &value : parameters) {
    if (!(file >> value) || !std::isfinite(value)) {
      throw std::invalid_argument("checkpoint has missing or invalid weights");
    }
  }
  std::string extra;
  if (file >> extra) {
    throw std::invalid_argument("checkpoint contains extra data");
  }
  return parameters;
}

}  // namespace lab4
