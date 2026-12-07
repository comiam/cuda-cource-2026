/**
 * @file run_helpers.h
 * @brief Timing, device setup and log lines of the submission modes.
 */

#ifndef LAB4_UTILS_RUN_HELPERS_H
#define LAB4_UTILS_RUN_HELPERS_H

#include <chrono>

#include "modes/train.h"
#include "utils/data_io.h"

namespace lab4 {

using Clock = std::chrono::steady_clock;

double MsSince(Clock::time_point start);

/** Creates the CUDA context, so that its cost is not counted as training. */
void InitDevice();

/** Sizes and settings of the run. */
void PrintTrainHeader(const Trainer& trainer, const Points& train,
                      const Points& val, const TrainConfig& config);

/** MSE of the constant mean training label, then of the untrained network. */
void PrintBaselines(Trainer& trainer, const Points& train, const Points& val);

/** "<label> train_mse=... [val_mse=...]" for the current network. */
void PrintMse(const char* label, Trainer& trainer, const Points& train,
              const Points& val);

/** Mean batch loss of the epoch and the val MSE. Waits for the GPU. */
void PrintEpoch(int epoch, Trainer& trainer, const Points& val);

}  // namespace lab4

#endif  // LAB4_UTILS_RUN_HELPERS_H
