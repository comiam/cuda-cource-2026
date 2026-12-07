/**
 * @file data_io.cpp
 * @brief Text files: training points, inputs, predictions and checkpoints.
 *
 * Checkpoint format (text, about 1 KiB):
 *   lab4-mlp <hidden_size>
 *   x_mean <value>
 *   x_scale <value>
 *   params <count>
 *   <count values, one per line: w1 | b1 | w2 | b2>
 */

#include "utils/data_io.h"

// Standard library and the remaining project headers.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <utility>

#include "kernels/mlp.h"
#include "utils/errors.h"

namespace lab4 {
namespace {

const char* const checkpoint_magic = "lab4-mlp";

std::ifstream OpenInput(const std::string& path) {
  std::ifstream file(path);
  if (!file) {
    throw InputError("cannot open '" + path + "'");
  }
  return file;
}

// Splits a line into finite numbers. Throws InputError naming the line.
std::vector<float> ParseLine(const std::string& line,
                             const std::string& where) {
  std::istringstream stream(line);
  std::vector<float> values;
  std::string token;
  while (stream >> token) {
    char* end = nullptr;
    const double value = std::strtod(token.c_str(), &end);
    if (*end != '\0' || !std::isfinite(value) ||
        !std::isfinite(static_cast<float>(value))) {
      throw InputError(where + ": '" + token + "' is not a finite number");
    }
    values.push_back(static_cast<float>(value));
  }
  return values;
}

// Reads every non-blank line, which must hold min_columns..max_columns
// numbers.
std::vector<std::vector<float>> ReadRows(const std::string& path,
                                         std::size_t min_columns,
                                         std::size_t max_columns) {
  std::ifstream file = OpenInput(path);
  std::vector<std::vector<float>> rows;
  std::string line;
  for (int line_no = 1; std::getline(file, line); ++line_no) {
    const std::string where = path + ":" + std::to_string(line_no);
    std::vector<float> values = ParseLine(line, where);
    if (values.empty()) {
      continue;
    }
    if (values.size() < min_columns || values.size() > max_columns) {
      const std::string expected = min_columns == max_columns
                                       ? std::to_string(min_columns)
                                       : std::to_string(min_columns) + " or " +
                                             std::to_string(max_columns);
      throw InputError(where + ": expected " + expected + " numbers");
    }
    rows.push_back(std::move(values));
  }
  if (rows.empty()) {
    throw InputError("'" + path + "' has no data");
  }
  return rows;
}

// Reads "<name> <number>" and checks the name.
double ReadField(std::istream& in, const char* name, const std::string& path) {
  std::string key;
  double value = 0.0;
  if (!(in >> key >> value) || key != name || !std::isfinite(value)) {
    throw InputError("checkpoint '" + path + "': bad or missing '" + name +
                     "'");
  }
  return value;
}

}  // namespace

Points ReadPoints(const std::string& path) {
  Points points;
  for (const std::vector<float>& row : ReadRows(path, 2, 2)) {
    points.x.push_back(row[0]);
    points.y.push_back(row[1]);
  }
  return points;
}

std::vector<float> ReadInputs(const std::string& path) {
  std::vector<float> x;
  for (const std::vector<float>& row : ReadRows(path, 1, 2)) {
    x.push_back(row[0]);
  }
  return x;
}

void WritePredictions(const std::string& path,
                      const std::vector<float>& values) {
  std::FILE* file = std::fopen(path.c_str(), "w");
  if (file == nullptr) {
    throw RuntimeFailure("cannot write '" + path + "'");
  }
  bool ok = true;
  for (const float value : values) {
    ok = ok && std::fprintf(file, "%.9g\n", value) > 0;
  }
  ok = std::fclose(file) == 0 && ok;
  if (!ok) {
    throw RuntimeFailure("error while writing '" + path + "'");
  }
}

void SaveCheckpoint(const std::string& path, const Checkpoint& checkpoint) {
  std::FILE* file = std::fopen(path.c_str(), "w");
  if (file == nullptr) {
    throw RuntimeFailure("cannot write '" + path + "'");
  }
  bool ok = std::fprintf(file, "%s %d\nx_mean %.9g\nx_scale %.9g\nparams %zu\n",
                         checkpoint_magic, hidden_size, checkpoint.x_mean,
                         checkpoint.x_scale, checkpoint.params.size()) > 0;
  for (const float value : checkpoint.params) {
    ok = ok && std::fprintf(file, "%.9g\n", value) > 0;
  }
  ok = std::fclose(file) == 0 && ok;
  if (!ok) {
    throw RuntimeFailure("error while writing '" + path + "'");
  }
}

Checkpoint LoadCheckpoint(const std::string& path) {
  std::ifstream file = OpenInput(path);
  std::string magic;
  int hidden = 0;
  if (!(file >> magic >> hidden) || magic != checkpoint_magic ||
      hidden != hidden_size) {
    throw InputError("'" + path + "' is not a lab4-mlp checkpoint with " +
                     std::to_string(hidden_size) + " hidden units");
  }
  Checkpoint checkpoint;
  checkpoint.x_mean = static_cast<float>(ReadField(file, "x_mean", path));
  checkpoint.x_scale = static_cast<float>(ReadField(file, "x_scale", path));
  if (ReadField(file, "params", path) != param_count ||
      !(checkpoint.x_scale > 0.0f)) {
    throw InputError("checkpoint '" + path + "': bad header");
  }
  checkpoint.params.resize(param_count);
  for (float& value : checkpoint.params) {
    if (!(file >> value) || !std::isfinite(value)) {
      throw InputError("checkpoint '" + path + "': bad parameter values");
    }
  }
  return checkpoint;
}

}  // namespace lab4
