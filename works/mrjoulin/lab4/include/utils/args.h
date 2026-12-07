/**
 * @file args.h
 * @brief Command lines of submission and bench.
 */

#ifndef LAB4_UTILS_ARGS_H
#define LAB4_UTILS_ARGS_H

#include <string>
#include <vector>

#include "modes/train.h"

namespace lab4 {

/** eval looks for this file in the directory of --input. */
inline constexpr const char* checkpoint_name = "model.ckpt";

enum class Mode { Train, Eval };

/** Arguments of submission. */
struct Options {
  Mode mode = Mode::Eval;
  std::string input_path;
  std::string output_path;
  std::string val_path;
  TrainConfig train;
};

/** Arguments of bench. */
struct BenchOptions {
  int points = 1000;
  std::vector<int> batches = {16, 32, 64, 128, 256};
  int epochs = 50;
};

/** --help text of submission. */
void PrintUsage(const char* program);

/** Flag-value pairs of submission. Throws InputError. */
Options ParseArgs(const std::vector<std::string>& args);

/** Flag-value pairs of bench. Throws InputError or std::invalid_argument. */
BenchOptions ParseBenchArgs(const std::vector<std::string>& args);

}  // namespace lab4

#endif  // LAB4_UTILS_ARGS_H
