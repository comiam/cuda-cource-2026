/**
 * @file args.cpp
 * @brief Command lines of submission and bench.
 */

#include "utils/args.h"

// Standard library and the remaining project headers.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sstream>

#include "utils/errors.h"

namespace lab4 {
namespace {

constexpr int max_batch = 1 << 20;
constexpr int max_steps = 100000000;

long ParseInteger(const std::string& flag, const std::string& text, long min,
                  long max) {
  char* end = nullptr;
  const long value = std::strtol(text.c_str(), &end, 10);
  if (text.empty() || *end != '\0' || value < min || value > max) {
    throw InputError("bad value '" + text + "' for " + flag + " (use " +
                     std::to_string(min) + ".." + std::to_string(max) + ")");
  }
  return value;
}

float ParseRate(const std::string& text) {
  char* end = nullptr;
  const float value = std::strtof(text.c_str(), &end);
  if (text.empty() || *end != '\0' || !std::isfinite(value) || value <= 0.0f) {
    throw InputError("bad value '" + text + "' for --lr (use a number > 0)");
  }
  return value;
}

Mode ParseMode(const std::string& name) {
  if (name == "train") {
    return Mode::Train;
  }
  if (name == "eval") {
    return Mode::Eval;
  }
  throw InputError("unknown mode '" + name + "' (use train or eval)");
}

Loop ParseLoop(const std::string& name) {
  for (const Loop loop : all_loops) {
    if (name == LoopName(loop)) {
      return loop;
    }
  }
  throw InputError("unknown loop '" + name + "' (use copy, resident or graph)");
}

// Training flags. Returns false for a flag it does not know.
bool ParseTrainFlag(const std::string& flag, const std::string& value,
                    Options& options) {
  TrainConfig& train = options.train;
  if (flag == "--val") {
    options.val_path = value;
  } else if (flag == "--batch") {
    train.batch = static_cast<int>(ParseInteger(flag, value, 1, max_batch));
  } else if (flag == "--steps") {
    train.steps = static_cast<int>(ParseInteger(flag, value, 1, max_steps));
  } else if (flag == "--lr") {
    train.lr = ParseRate(value);
  } else if (flag == "--seed") {
    train.seed =
        static_cast<std::uint32_t>(ParseInteger(flag, value, 0, 4294967295L));
  } else if (flag == "--loop") {
    train.loop = ParseLoop(value);
  } else {
    return false;
  }
  return true;
}

// Comma-separated integers, "16,32,64".
std::vector<int> ParseList(const std::string& text) {
  std::vector<int> values;
  std::stringstream stream(text);
  std::string item;
  while (std::getline(stream, item, ',')) {
    values.push_back(std::stoi(item));
  }
  return values;
}

}  // namespace

void PrintUsage(const char* program) {
  std::printf(
      "Usage: %s --mode train --input <train.txt> --output <model.ckpt>\n"
      "          [--val <val.txt>] [--batch N] [--steps N] [--lr X]\n"
      "          [--seed N] [--loop copy|resident|graph]\n"
      "       %s [--mode eval] --input <test.txt> --output <pred.txt>\n"
      "       %s --help\n"
      "\n"
      "Perceptron 1 -> 16 (tanh) -> 1 trained with mini-batch SGD on MSE.\n"
      "\n"
      "Modes:\n"
      "  train  input: one \"x y\" pair per line; trains from scratch and\n"
      "         writes a text checkpoint (about 1 KiB) to --output\n"
      "  eval   default. input: one x per line (a second column is\n"
      "         ignored); loads %s from the directory of --input and\n"
      "         writes one prediction per line to --output\n"
      "\n"
      "Training options (defaults):\n"
      "  --val <file>  points for the validation MSE in the log (none)\n"
      "  --batch N     mini-batch size (%d); the last batch of an epoch\n"
      "                takes the remaining N %% batch points\n"
      "  --steps N     minimum number of SGD updates, run in whole epochs\n"
      "                (%d)\n"
      "  --lr X        learning rate (%g)\n"
      "  --seed N      seed for the initial weights and shuffling (%u)\n"
      "  --loop L      copy: copy each batch and read its loss;\n"
      "                resident: data stays on the GPU;\n"
      "                graph: resident, one CUDA graph per epoch (default)\n"
      "\n"
      "Blank lines are skipped. Exit codes: 0 success, 1 runtime error,\n"
      "2 bad arguments or input (also a missing or broken checkpoint).\n",
      program, program, program, checkpoint_name, default_batch, default_steps,
      static_cast<double>(default_lr), default_seed);
}

Options ParseArgs(const std::vector<std::string>& args) {
  Options options;
  for (std::size_t i = 0; i < args.size(); i += 2) {
    const std::string& flag = args[i];
    if (i + 1 >= args.size()) {
      throw InputError("missing value for " + flag);
    }
    const std::string& value = args[i + 1];
    if (flag == "--input") {
      options.input_path = value;
    } else if (flag == "--output") {
      options.output_path = value;
    } else if (flag == "--mode") {
      options.mode = ParseMode(value);
    } else if (!ParseTrainFlag(flag, value, options)) {
      throw InputError("unknown argument '" + flag + "'");
    }
  }
  if (options.input_path.empty() || options.output_path.empty()) {
    throw InputError("--input and --output are required");
  }
  return options;
}

BenchOptions ParseBenchArgs(const std::vector<std::string>& args) {
  BenchOptions options;
  for (std::size_t i = 0; i + 1 < args.size(); i += 2) {
    if (args[i] == "--points") {
      options.points = std::stoi(args[i + 1]);
    } else if (args[i] == "--batches") {
      options.batches = ParseList(args[i + 1]);
    } else if (args[i] == "--epochs") {
      options.epochs = std::stoi(args[i + 1]);
    } else {
      throw InputError("unknown argument '" + args[i] + "'");
    }
  }
  return options;
}

}  // namespace lab4
