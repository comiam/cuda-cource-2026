#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>

#include "utils.h"

namespace {

bool IsSupportedTile(int tile) { return tile == 8 || tile == 16 || tile == 32; }

bool HasSeparator(std::istream& file) {
  const int next = file.peek();
  return next == std::char_traits<char>::eof() || std::isspace(next);
}

int ReadDimension(std::istream& file) {
  int dimension = 0;
  if (!(file >> dimension) || dimension <= 0 || !HasSeparator(file)) {
    throw std::invalid_argument("Expected positive M K N dimensions");
  }
  return dimension;
}

std::vector<float> ReadMatrix(std::istream& file, std::size_t count) {
  std::vector<float> values;
  for (std::size_t idx = 0; idx < count; ++idx) {
    float value = 0.0f;
    if (!(file >> value) || !std::isfinite(value) || !HasSeparator(file)) {
      throw std::invalid_argument("Expected finite FP32 matrix elements");
    }
    values.push_back(value);
  }
  return values;
}

double ComputeGflops(MatmulShape shape, double milliseconds) {
  return 2.0 * shape.m * shape.k * shape.n / (milliseconds * 1.0e6);
}

}  // namespace

Options ParseOptions(int argc, char** argv) {
  Options options;
  for (int idx = 1; idx < argc; idx += 2) {
    const std::string flag = argv[idx];
    if (idx + 1 == argc) {
      throw std::invalid_argument("Missing value for " + flag);
    }
    const std::string value = argv[idx + 1];
    if (value.empty() || value.compare(0, 2, "--") == 0) {
      throw std::invalid_argument("Missing value for " + flag);
    }

    if (flag == "--input") {
      options.input = value;
    } else if (flag == "--output") {
      options.output = value;
    } else if (flag == "--mode") {
      options.mode = value;
    } else if (flag == "--experiments") {
      options.experiments = value;
    } else {
      throw std::invalid_argument("Unknown argument: " + flag);
    }
  }

  if (options.input.empty() || options.output.empty()) {
    throw std::invalid_argument("--input and --output are required");
  }
  if (options.mode != "naive" && options.mode != "tiled") {
    throw std::invalid_argument("--mode must be naive or tiled");
  }
  return options;
}

void PrintHelp() {
  std::cout
      << "Usage: submission --input PATH --output PATH "
         "[--mode naive|tiled] [--experiments PATH]\n"
         "       submission --check [--report PATH]\n"
         "       submission --generate M K N --output PATH\n"
         "Input: positive M K N, then A (M x K) and B (K x N), "
         "finite FP32, row-major.\n"
         "Output: M N, then C (M x N) in row-major order. "
         "Default mode: tiled.\n"
         "Experiments: tile warmups repeats per line. Tiles: 8, 16, 32. "
         "Compares naive, tiled and cuBLAS; the first tile is used "
         "for --output.\n"
         "Check report: build/runtime/validation-report.txt by default.\n";
}

InputMatrices ReadInput(const std::string& path) {
  std::ifstream file(path);
  file.imbue(std::locale::classic());
  if (!file) {
    throw std::invalid_argument("Cannot open input: " + path);
  }

  InputMatrices input;
  input.shape = {ReadDimension(file), ReadDimension(file), ReadDimension(file)};
  const MatmulShape shape = input.shape;
  input.h_a = ReadMatrix(file, static_cast<std::size_t>(shape.m) * shape.k);
  input.h_b = ReadMatrix(file, static_cast<std::size_t>(shape.k) * shape.n);
  file >> std::ws;
  if (file.bad() || !file.eof()) {
    throw std::invalid_argument("Unexpected data after matrices");
  }
  return input;
}

std::vector<Experiment> ReadExperiments(const std::string& path) {
  if (path.empty()) {
    return {};
  }

  std::ifstream file(path);
  if (!file) {
    throw std::invalid_argument("Cannot open experiments: " + path);
  }

  std::vector<Experiment> experiments;
  std::string line;
  while (std::getline(file, line)) {
    std::istringstream row(line);
    row >> std::ws;
    if (row.eof()) {
      continue;
    }
    Experiment experiment{};
    std::string extra;
    if (!(row >> experiment.tile) || !HasSeparator(row) ||
        !(row >> experiment.warmups) || !HasSeparator(row) ||
        !(row >> experiment.repeats) || (row >> extra) ||
        !IsSupportedTile(experiment.tile) || experiment.warmups < 0 ||
        experiment.repeats <= 0) {
      throw std::invalid_argument("Expected tile warmups repeats on each line");
    }
    experiments.push_back(experiment);
  }

  if (file.bad() || experiments.empty()) {
    throw std::invalid_argument("Cannot read experiment settings: " + path);
  }
  return experiments;
}

namespace {

void WriteRows(std::ostream& file, int rows, int columns,
               const std::vector<float>& values) {
  file << std::setprecision(std::numeric_limits<float>::max_digits10);
  for (int row = 0; row < rows; ++row) {
    const std::size_t row_start = static_cast<std::size_t>(row) * columns;
    for (int col = 0; col < columns; ++col) {
      file << values[row_start + col] << (col + 1 == columns ? '\n' : ' ');
    }
  }
}

void FinishOutput(std::ofstream& file, const std::string& path) {
  file.close();
  if (!file) {
    throw std::runtime_error("Cannot write output: " + path);
  }
}

}  // namespace

void WriteInput(std::ostream& out, const InputMatrices& input) {
  out.imbue(std::locale::classic());
  const MatmulShape shape = input.shape;
  out << shape.m << ' ' << shape.k << ' ' << shape.n << '\n';
  WriteRows(out, shape.m, shape.k, input.h_a);
  WriteRows(out, shape.k, shape.n, input.h_b);
}

void WriteInput(const std::string& path, const InputMatrices& input) {
  std::ofstream file(path, std::ios::binary);
  WriteInput(file, input);
  FinishOutput(file, path);
}

void WriteResult(std::ostream& out, MatmulShape shape,
                 const std::vector<float>& h_c) {
  out.imbue(std::locale::classic());
  out << shape.m << ' ' << shape.n << '\n';
  WriteRows(out, shape.m, shape.n, h_c);
}

void WriteOutput(const std::string& path, MatmulShape shape,
                 const std::vector<float>& h_c) {
  std::ofstream file(path, std::ios::binary);
  WriteResult(file, shape, h_c);
  FinishOutput(file, path);
}

void CheckCuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

int ReportCudaStatus(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) {
    return 0;
  }
  std::cerr << operation << ": " << cudaGetErrorString(status) << '\n';
  return 1;
}

float ElapsedTime(cudaEvent_t start, cudaEvent_t end) {
  float milliseconds = 0.0f;
  CheckCuda(cudaEventElapsedTime(&milliseconds, start, end),
            "cudaEventElapsedTime");
  return milliseconds;
}

double Median(std::vector<double> samples) {
  std::sort(samples.begin(), samples.end());
  const std::size_t middle = samples.size() / 2;
  if (samples.size() % 2 == 0) {
    return (samples[middle - 1] + samples[middle]) / 2.0;
  }
  return samples[middle];
}

void PrintStatistics(const char* mode, const Experiment& experiment,
                     MatmulShape shape, const std::vector<RunTimes>& samples,
                     double max_difference) {
  std::vector<double> h2d;
  std::vector<double> compute;
  std::vector<double> d2h;
  std::vector<double> total;
  for (const RunTimes& sample : samples) {
    h2d.push_back(sample.h2d);
    compute.push_back(sample.compute);
    d2h.push_back(sample.d2h);
    total.push_back(sample.total);
  }

  const double compute_median = Median(compute);
  std::cout << std::fixed << std::setprecision(4) << mode
            << " tile=" << experiment.tile << " warmups=" << experiment.warmups
            << " repeats=" << experiment.repeats << " h2d_ms=" << Median(h2d)
            << " compute_ms=" << compute_median << " d2h_ms=" << Median(d2h)
            << " total_ms=" << Median(total)
            << " GFLOP/s=" << ComputeGflops(shape, compute_median)
            << " max_abs_diff=" << std::scientific << max_difference << '\n';
}
