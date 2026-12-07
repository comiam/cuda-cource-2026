#include <algorithm>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string_view>

#include "matmul_gpu.h"
#include "validation.h"

namespace {

constexpr unsigned int SEED = 2026;

struct CheckedResults {
  std::vector<float> naive;
  std::vector<float> tiled;
  std::vector<float> cublas;
};

int ParseDimension(std::string_view text) {
  int value = 0;
  const char* end = text.data() + text.size();
  const auto parsed = std::from_chars(text.data(), end, value);
  if (parsed.ec != std::errc{} || parsed.ptr != end || value <= 0) {
    throw std::invalid_argument("Expected positive M K N dimensions");
  }
  return value;
}

InputMatrices GenerateInput(MatmulShape shape, std::mt19937& rng) {
  InputMatrices input;
  input.shape = shape;
  input.h_a.resize(static_cast<std::size_t>(shape.m) * shape.k);
  input.h_b.resize(static_cast<std::size_t>(shape.k) * shape.n);
  // mt19937 выдаёт 32 бита. Старшие 24 дают точно представимое число FP32.
  for (auto* values : {&input.h_a, &input.h_b}) {
    for (float& value : *values) {
      value = static_cast<float>(rng() >> 8) * 0x1p-23f - 1.0f;
    }
  }
  return input;
}

CheckedResults ComputeCheckedResults(const InputMatrices& input, int tile,
                                     cublasHandle_t handle) {
  const MatmulShape shape = input.shape;
  const std::size_t count = static_cast<std::size_t>(shape.m) * shape.n;
  CheckedResults results{std::vector<float>(count), std::vector<float>(count),
                         std::vector<float>(count)};
  DeviceMatrices device;
  TimingEvents events;
  try {
    PrepareGpu(input, device, events, handle, count, Options{});
    RunOnce(input, device, results.naive, MakeLaunch(shape, tile, "naive"),
            events, handle);
    RunOnce(input, device, results.tiled, MakeLaunch(shape, tile, "tiled"),
            events, handle);
    RunOnce(input, device, results.cublas, MakeLaunch(shape, tile, "cuBLAS"),
            events, handle);
  } catch (...) {
    ReleaseGpuResources(device, events, nullptr);
    throw;
  }
  if (ReleaseGpuResources(device, events, nullptr) != 0) {
    throw std::runtime_error("Cannot release check buffers");
  }
  return results;
}

std::vector<double> MakeTolerance(const ReferenceMatrices& reference, int k,
                                  bool exact) {
  std::vector<double> tolerance(reference.expected.size());
  if (exact) {
    return tolerance;
  }

  const double qu32 = (2.0 * k) * 0x1p-24;
  const double qu64 = (2.0 * k) * 0x1p-53;
  const double gamma32 = qu32 / (1.0 - qu32);
  const double gamma64 = qu64 / (1.0 - qu64);
  for (std::size_t idx = 0; idx < tolerance.size(); ++idx) {
    const double bound =
        (gamma32 + gamma64) * reference.magnitude[idx] / (1.0 - gamma64);
    tolerance[idx] =
        std::nextafter(bound, std::numeric_limits<double>::infinity());
  }
  return tolerance;
}

void WriteReportSection(std::ostream& report, const char* label,
                        const std::string& text) {
  report << '\n' << label << " (" << text.size() << " bytes):\n" << text;
}

void ReportExact(std::ostream& report, const InputMatrices& input,
                 const CheckedResults& results) {
  std::ostringstream input_text;
  std::ostringstream naive;
  std::ostringstream tiled;
  std::ostringstream cublas;
  WriteInput(input_text, input);
  WriteResult(naive, input.shape, results.naive);
  WriteResult(tiled, input.shape, results.tiled);
  WriteResult(cublas, input.shape, results.cublas);

  const std::string naive_text = naive.str();
  const std::string tiled_text = tiled.str();
  const std::string cublas_text = cublas.str();
  if (naive_text != cublas_text || tiled_text != cublas_text) {
    throw std::runtime_error("Serialized FP32 outputs differ byte for byte");
  }

  // Те же байты записал бы обычный --output с этим форматом результата.
  WriteReportSection(report, "input", input_text.str());
  WriteReportSection(report, "cuBLAS", cublas_text);
  WriteReportSection(report, "naive", naive_text);
  WriteReportSection(report, "tiled", tiled_text);
  report << "\nByte-for-byte comparison: cuBLAS == naive == tiled (PASS)\n\n";
}

void CheckMode(const char* mode, const std::vector<float>& result,
               const std::vector<float>& cublas,
               const ReferenceMatrices& reference,
               const std::vector<double>& tolerance, std::ostream& report) {
  double max_fp64_error = 0.0;
  double max_cublas_error = 0.0;
  for (std::size_t idx = 0; idx < result.size(); ++idx) {
    const double fp64_error = std::abs(result[idx] - reference.expected[idx]);
    const double cublas_error =
        std::abs(static_cast<double>(result[idx]) - cublas[idx]);
    const double cublas_fp64_error =
        std::abs(cublas[idx] - reference.expected[idx]);
    if (!(fp64_error <= tolerance[idx] && cublas_fp64_error <= tolerance[idx] &&
          cublas_error <= 2 * tolerance[idx])) {
      throw std::runtime_error(std::string(mode) +
                               ": FP32 error exceeds tolerance");
    }
    max_fp64_error = std::max(max_fp64_error, fp64_error);
    max_cublas_error = std::max(max_cublas_error, cublas_error);
  }
  report << mode << " cuBLAS=" << std::scientific << max_cublas_error
         << " FP64=" << max_fp64_error << " PASS\n";
}

void CheckCase(const InputMatrices& input, int tile, bool exact,
               cublasHandle_t handle, std::ostream& report) {
  const MatmulShape shape = input.shape;
  report << shape.m << 'x' << shape.k << 'x' << shape.n << " tile=" << tile
         << '\n';
  const ReferenceMatrices reference = ComputeReference(input, handle);
  const auto tolerance = MakeTolerance(reference, shape.k, exact);
  const CheckedResults results = ComputeCheckedResults(input, tile, handle);
  CheckMode("naive", results.naive, results.cublas, reference, tolerance,
            report);
  CheckMode("tiled", results.tiled, results.cublas, reference, tolerance,
            report);
  if (exact) {
    ReportExact(report, input, results);
  }
}

void RunChecks(const std::string& report_path) {
  cublasHandle_t handle = nullptr;
  std::ostringstream report;
  CheckCublas(cublasCreate(&handle), "cublasCreate");
  try {
    const InputMatrices example{
        {2, 3, 2}, {1, 2, 3, 4, 5, 6}, {7, 8, 9, 10, 11, 12}};
    const InputMatrices scalar{{1, 1, 1}, {1.25f}, {-0.5f}};
    CheckCase(example, DEFAULT_TILE, true, handle, report);
    CheckCase(scalar, DEFAULT_TILE, true, handle, report);

    std::mt19937 rng(SEED);
    const MatmulShape shapes[] = {
        {16, 16, 16}, {17, 15, 33}, {127, 65, 257}, {256, 256, 256}};
    for (const MatmulShape shape : shapes) {
      CheckCase(GenerateInput(shape, rng), DEFAULT_TILE, false, handle, report);
    }

    const InputMatrices rectangular = GenerateInput({127, 65, 257}, rng);
    for (int tile : {8, 16, 32}) {
      CheckCase(rectangular, tile, false, handle, report);
    }
  } catch (...) {
    cublasDestroy(handle);
    throw;
  }
  CheckCublas(cublasDestroy(handle), "cublasDestroy");

  std::ofstream file(report_path, std::ios::binary);
  file << report.str();
  file.close();
  if (!file) {
    throw std::runtime_error("Cannot write report: " + report_path);
  }
  std::cout << "Validation PASS. Report: " << report_path << '\n';
}

}  // namespace

int RunUtility(int argc, char** argv) {
  try {
    if (std::string_view(argv[1]) == "--generate") {
      if (argc != 7 || std::string_view(argv[5]) != "--output") {
        throw std::invalid_argument(
            "Usage: submission --generate M K N --output PATH");
      }
      const MatmulShape shape{ParseDimension(argv[2]), ParseDimension(argv[3]),
                              ParseDimension(argv[4])};
      std::mt19937 rng(SEED);
      WriteInput(argv[6], GenerateInput(shape, rng));
    } else {
      if (argc != 2 && (argc != 4 || std::string_view(argv[2]) != "--report")) {
        throw std::invalid_argument(
            "Usage: submission --check [--report PATH]");
      }
      if (argc == 4) {
        RunChecks(argv[3]);
      } else {
        std::filesystem::create_directories("build/runtime");
        RunChecks("build/runtime/validation-report.txt");
      }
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
