/**
 * @file bench.cu
 * @brief Time of a training epoch for every loop variant and batch size.
 *
 * Usage: bench [--points N] [--batches B1,B2,...] [--epochs E]
 *
 * Data: N points, x uniform in [-pi, pi], y = sin(x) (mt19937, seed 2026).
 * For every loop and batch size a fresh Trainer is built (not timed), two
 * warm-up epochs run (the graph loop captures its graph in the second one),
 * then E epochs are timed one by one with a CPU clock, each up to a stream
 * synchronize. The table gives median, min and max of the epoch time, the
 * median per update and the MSE on the training set after all epochs.
 */

#include "utils/args.h"

// CUDA runtime, standard library and the remaining project headers.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <random>
#include <string>
#include <vector>

#include "modes/train.h"
#include "utils/cuda_utils.h"
#include "utils/data_io.h"

namespace lab4 {
namespace {

constexpr int warmup_epochs = 2;
constexpr std::uint32_t data_seed = 2026;
constexpr double pi = 3.14159265358979323846;

using Clock = std::chrono::steady_clock;

Points SinPoints(int count) {
  std::mt19937 rng(data_seed);
  std::uniform_real_distribution<double> dist(-pi, pi);
  Points points;
  for (int i = 0; i < count; ++i) {
    const double x = dist(rng);
    points.x.push_back(static_cast<float>(x));
    points.y.push_back(static_cast<float>(std::sin(x)));
  }
  return points;
}

double Median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const std::size_t mid = values.size() / 2;
  return values.size() % 2 == 1 ? values[mid]
                                : 0.5 * (values[mid - 1] + values[mid]);
}

void BenchOne(const Points& points, Loop loop, int batch, int epochs) {
  TrainConfig config;
  config.batch = batch;
  config.loop = loop;
  Trainer trainer(points, config);
  for (int e = 0; e < warmup_epochs; ++e) {
    trainer.RunEpoch();
  }
  trainer.Synchronize();
  std::vector<double> epoch_ms;
  for (int e = 0; e < epochs; ++e) {
    const Clock::time_point start = Clock::now();
    trainer.RunEpoch();
    trainer.Synchronize();
    epoch_ms.push_back(
        std::chrono::duration<double, std::milli>(Clock::now() - start)
            .count());
  }
  const double median = Median(epoch_ms);
  std::printf("%9s %6d %8d %10.3f %10.3f %10.3f %10.2f %12.3e\n",
              LoopName(loop), batch, trainer.BatchesPerEpoch(), median,
              *std::min_element(epoch_ms.begin(), epoch_ms.end()),
              *std::max_element(epoch_ms.begin(), epoch_ms.end()),
              1000.0 * median / trainer.BatchesPerEpoch(), trainer.Mse(points));
}

int Run(const BenchOptions& options) {
  const Points points = SinPoints(options.points);
  CUDA_CHECK(cudaFree(nullptr));
  std::printf("points=%d epochs=%d (after %d warm-up)\n", options.points,
              options.epochs, warmup_epochs);
  std::printf("%9s %6s %8s %10s %10s %10s %10s %12s\n", "loop", "batch",
              "updates", "epoch_ms", "min_ms", "max_ms", "us/update",
              "train_mse");
  for (const int batch : options.batches) {
    for (const Loop loop : all_loops) {
      BenchOne(points, loop, batch, options.epochs);
    }
  }
  return EXIT_SUCCESS;
}

}  // namespace
}  // namespace lab4

int main(int argc, char** argv) {
  try {
    const std::vector<std::string> args(argv + 1, argv + argc);
    return lab4::Run(lab4::ParseBenchArgs(args));
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return EXIT_FAILURE;
  }
}
