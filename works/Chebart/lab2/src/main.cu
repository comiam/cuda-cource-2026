#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string_view>

#include "matmul_gpu.h"
#include "validation.h"

RunTimes RunOnce(const InputMatrices& input, const DeviceMatrices& device,
                 std::vector<float>& h_c, const LaunchConfig& launch,
                 const TimingEvents& events, cublasHandle_t handle) {
  const std::size_t a_bytes = input.h_a.size() * sizeof(float);
  const std::size_t b_bytes = input.h_b.size() * sizeof(float);
  const std::size_t c_bytes = h_c.size() * sizeof(float);

  const auto start = std::chrono::steady_clock::now();
  CheckCuda(cudaEventRecord(events.start), "cudaEventRecord(start)");
  CheckCuda(cudaMemcpyAsync(device.d_a, input.h_a.data(), a_bytes,
                            cudaMemcpyHostToDevice),
            "copy A to GPU");
  CheckCuda(cudaMemcpyAsync(device.d_b, input.h_b.data(), b_bytes,
                            cudaMemcpyHostToDevice),
            "copy B to GPU");
  CheckCuda(cudaEventRecord(events.h2d_done), "cudaEventRecord(h2d_done)");

  ComputeMatmul(launch, input.shape, device, handle);
  CheckCuda(cudaEventRecord(events.compute_done),
            "cudaEventRecord(compute_done)");

  CheckCuda(
      cudaMemcpyAsync(h_c.data(), device.d_c, c_bytes, cudaMemcpyDeviceToHost),
      "copy C to CPU");
  CheckCuda(cudaEventRecord(events.d2h_done), "cudaEventRecord(d2h_done)");
  CheckCuda(cudaEventSynchronize(events.d2h_done), "cudaEventSynchronize");

  const std::chrono::duration<double, std::milli> total =
      std::chrono::steady_clock::now() - start;

  return {ElapsedTime(events.start, events.h2d_done),
          ElapsedTime(events.h2d_done, events.compute_done),
          ElapsedTime(events.compute_done, events.d2h_done), total.count()};
}

namespace {

constexpr const char* BENCHMARK_MODES[] = {"naive", "tiled", "cuBLAS"};

int RunSubmission(int argc, char** argv) {
  DeviceMatrices device;
  TimingEvents events;
  cublasHandle_t handle = nullptr;
  InputMatrices input;
  std::vector<float> h_c;
  std::vector<float> h_sample;
  int exit_code = 0;

  try {
    const Options options = ParseOptions(argc, argv);
    input = ReadInput(options.input);
    const MatmulShape shape = input.shape;
    const auto experiments = ReadExperiments(options.experiments);

    const int output_tile =
        experiments.empty() ? DEFAULT_TILE : experiments.front().tile;
    h_c.resize(static_cast<std::size_t>(shape.m) * shape.n);

    PrepareGpu(input, device, events, handle, h_c.size(), options);

    const LaunchConfig output_launch =
        MakeLaunch(shape, output_tile, options.mode.c_str());
    RunOnce(input, device, h_c, output_launch, events, handle);
    CheckResult(h_c);

    h_sample.resize(handle == nullptr ? 0 : h_c.size());
    for (const Experiment& experiment : experiments) {
      for (const char* mode : BENCHMARK_MODES) {
        const LaunchConfig launch = MakeLaunch(shape, experiment.tile, mode);
        for (int warmup = 0; warmup < experiment.warmups; ++warmup) {
          RunOnce(input, device, h_sample, launch, events, handle);
        }

        std::vector<RunTimes> samples;
        for (int repeat = 0; repeat < experiment.repeats; ++repeat) {
          samples.push_back(
              RunOnce(input, device, h_sample, launch, events, handle));
        }

        CheckResult(h_sample);
        const double max_difference = MaxDifference(h_sample, h_c);
        PrintStatistics(mode, experiment, shape, samples, max_difference);
      }
    }

    WriteOutput(options.output, shape, h_c);
  } catch (const std::invalid_argument& error) {
    std::cerr << error.what() << '\n';
    exit_code = 2;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    exit_code = 1;
  }

  return std::max(exit_code, ReleaseGpuResources(device, events, handle));
}

}  // namespace

int main(int argc, char** argv) {
  const std::string_view command = argc > 1 ? argv[1] : "";
  if (argc == 2 && command == "--help") {
    PrintHelp();
    return 0;
  }
  if (command == "--check" || command == "--generate") {
    return RunUtility(argc, argv);
  }
  return RunSubmission(argc, argv);
}
