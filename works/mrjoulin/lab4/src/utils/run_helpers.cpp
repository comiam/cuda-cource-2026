/**
 * @file run_helpers.cpp
 * @brief Timing, device setup and log lines of the submission modes.
 */

#include "utils/run_helpers.h"

// CUDA runtime, standard library and the remaining project headers.
#include <cuda_runtime.h>

#include <cstdio>

#include "utils/cuda_utils.h"
#include "utils/errors.h"

namespace lab4 {
namespace {

// MSE of a constant prediction equal to the mean training label.
double ConstantMse(const Points& points, double mean_y) {
  double sum = 0.0;
  for (const float y : points.y) {
    sum += (y - mean_y) * (y - mean_y);
  }
  return sum / static_cast<double>(points.y.size());
}

}  // namespace

double MsSince(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

void InitDevice() {
  int device_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&device_count));
  if (device_count == 0) {
    throw RuntimeFailure("no CUDA device found");
  }
  CUDA_CHECK(cudaFree(nullptr));
}

void PrintTrainHeader(const Trainer& trainer, const Points& train,
                      const Points& val, const TrainConfig& config) {
  std::printf(
      "train points=%zu val_points=%zu batch=%d batches_per_epoch=%d "
      "epochs=%d lr=%g seed=%u loop=%s\n",
      train.x.size(), val.x.size(), config.batch, trainer.BatchesPerEpoch(),
      trainer.Epochs(), static_cast<double>(config.lr), config.seed,
      LoopName(config.loop));
}

void PrintBaselines(Trainer& trainer, const Points& train, const Points& val) {
  double mean_y = 0.0;
  for (const float y : train.y) {
    mean_y += y;
  }
  mean_y /= static_cast<double>(train.y.size());
  std::printf("baseline const=%.6f train_mse=%.4e", mean_y,
              ConstantMse(train, mean_y));
  if (!val.x.empty()) {
    std::printf(" val_mse=%.4e", ConstantMse(val, mean_y));
  }
  std::printf("\n");
  PrintMse("untrained", trainer, train, val);
}

void PrintMse(const char* label, Trainer& trainer, const Points& train,
              const Points& val) {
  std::printf("%s train_mse=%.4e", label, trainer.Mse(train));
  if (!val.x.empty()) {
    std::printf(" val_mse=%.4e", trainer.Mse(val));
  }
  std::printf("\n");
}

void PrintEpoch(int epoch, Trainer& trainer, const Points& val) {
  std::printf("epoch %d updates %lld train_loss=%.4e", epoch,
              static_cast<long long>(epoch) * trainer.BatchesPerEpoch(),
              trainer.LastEpochLoss());
  if (!val.x.empty()) {
    std::printf(" val_mse=%.4e", trainer.Mse(val));
  }
  std::printf("\n");
}

}  // namespace lab4
