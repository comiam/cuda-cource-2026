/**
 * @file main.cu
 * @brief Lab 4 submission: perceptron 1 -> 16 -> 1 that learns y(x).
 *
 * train: reads "x y" pairs, trains from scratch with mini-batch SGD and
 * writes a checkpoint. eval (default): reads x values, loads model.ckpt from
 * the directory of the input file and writes one prediction per line.
 * Logs go to stdout, errors to stderr. Exit codes: 0 success, 1 runtime
 * error, 2 bad arguments or input.
 */

#include "utils/args.h"

// Standard library and the remaining project headers.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <string>
#include <vector>

#include "modes/eval.h"
#include "modes/train.h"
#include "utils/data_io.h"
#include "utils/errors.h"
#include "utils/run_helpers.h"

namespace lab4 {
namespace {

constexpr int exit_bad_input = 2;
constexpr int log_lines = 10;

int RunTrain(const Options& options) {
  const Points train = ReadPoints(options.input_path);
  const Points val =
      options.val_path.empty() ? Points{} : ReadPoints(options.val_path);
  Clock::time_point start = Clock::now();
  InitDevice();
  const double init_ms = MsSince(start);

  start = Clock::now();
  Trainer trainer(train, options.train);
  trainer.Synchronize();
  const double setup_ms = MsSince(start);
  PrintTrainHeader(trainer, train, val, options.train);
  PrintBaselines(trainer, train, val);

  start = Clock::now();
  const int epochs = trainer.Epochs();
  const int log_every = std::max(1, epochs / log_lines);
  for (int epoch = 1; epoch <= epochs; ++epoch) {
    trainer.RunEpoch();
    if (epoch % log_every == 0 || epoch == epochs) {
      PrintEpoch(epoch, trainer, val);
    }
  }
  trainer.Synchronize();
  const double train_ms = MsSince(start);

  PrintMse("final", trainer, train, val);
  std::printf("time init_ms=%.1f setup_ms=%.1f train_ms=%.1f\n", init_ms,
              setup_ms, train_ms);
  SaveCheckpoint(options.output_path, trainer.Result());
  std::printf("saved %s\n", options.output_path.c_str());
  return EXIT_SUCCESS;
}

int RunEval(const Options& options) {
  const std::filesystem::path checkpoint_path =
      std::filesystem::path(options.input_path).parent_path() / checkpoint_name;
  const Checkpoint checkpoint = LoadCheckpoint(checkpoint_path.string());
  const std::vector<float> x = ReadInputs(options.input_path);
  InitDevice();
  const std::vector<float> pred = Predict(checkpoint, x);
  WritePredictions(options.output_path, pred);
  std::printf("eval points=%zu checkpoint=%s output=%s\n", x.size(),
              checkpoint_path.string().c_str(), options.output_path.c_str());
  return EXIT_SUCCESS;
}

}  // namespace

int Main(int argc, char** argv) {
  const std::vector<std::string> args(argv + 1, argv + argc);
  for (const std::string& arg : args) {
    if (arg == "--help" || arg == "-h") {
      PrintUsage(argv[0]);
      return EXIT_SUCCESS;
    }
  }

  try {
    const Options options = ParseArgs(args);
    return options.mode == Mode::Train ? RunTrain(options) : RunEval(options);
  } catch (const InputError& error) {
    std::fprintf(stderr, "error: %s\nRun with --help for usage.\n",
                 error.what());
    return exit_bad_input;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "runtime error: %s\n", error.what());
    return EXIT_FAILURE;
  }
}

}  // namespace lab4

int main(int argc, char** argv) { return lab4::Main(argc, argv); }
