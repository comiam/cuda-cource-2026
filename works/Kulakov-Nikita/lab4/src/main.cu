#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "cuda_check.h"
#include "data_io.h"
#include "network.h"

namespace {

struct Options {
  std::string mode = "eval";
  std::filesystem::path input;
  std::filesystem::path output;
  std::filesystem::path validation;
  int batch = 32;
  int epochs = 500;
  int log_every = 100;
  float learning_rate = 0.1f;
  std::uint32_t seed = 2026;
  bool help = false;
};

class ArgumentError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

void PrintHelp() {
  std::cout
      << "Lab 4: cuDNN Perceptron\n"
      << "\n"
      << "Train:\n"
      << "  submission --mode train --input train.txt --output model.ckpt "
         "[options]\n"
      << "Eval (default mode):\n"
      << "  submission --input test.txt --output predictions.txt\n"
      << "  submission --mode eval --input test.txt --output predictions.txt\n"
      << "\n"
      << "Options:\n"
      << "  --mode train|eval   Operation, default: eval\n"
      << "  --input PATH       Input data\n"
      << "  --output PATH      Checkpoint for train, predictions for eval\n"
      << "  --val PATH         Optional validation pairs for training\n"
      << "  --batch N          Mini-batch size, default: 32\n"
      << "  --epochs N         Training epochs, default: 500\n"
      << "  --lr VALUE         SGD learning rate, default: 0.1\n"
      << "  --seed N           Initialization and shuffle seed, default: 2026\n"
      << "  --log-every N      Logging interval in epochs, default: 100\n"
      << "  --help             Show this help\n"
      << "\n"
      << "Train input: two finite numbers x y per line.\n"
      << "Eval input: one finite x per line. Eval loads model.ckpt from the "
         "input file directory.\n";
}

std::string ReadOptionValue(int &index, int argc, char **argv) {
  if (index + 1 >= argc) {
    throw ArgumentError(std::string("missing value for ") + argv[index]);
  }
  ++index;
  return argv[index];
}

int ParseInt(const std::string &value, const std::string &name) {
  std::size_t used = 0;
  int result = 0;
  try {
    result = std::stoi(value, &used);
  } catch (...) {
    throw ArgumentError("invalid integer for " + name);
  }
  if (used != value.size()) {
    throw ArgumentError("invalid integer for " + name);
  }
  return result;
}

float ParseFloat(const std::string &value, const std::string &name) {
  std::size_t used = 0;
  float result = 0.0f;
  try {
    result = std::stof(value, &used);
  } catch (...) {
    throw ArgumentError("invalid number for " + name);
  }
  if (used != value.size() || !std::isfinite(result)) {
    throw ArgumentError("invalid number for " + name);
  }
  return result;
}

void ParseOption(int &i, int argc, char **argv, Options *options) {
  std::string flag = argv[i];
  if (flag == "--help") {
    options->help = true;
  } else if (flag == "--mode") {
    options->mode = ReadOptionValue(i, argc, argv);
  } else if (flag == "--input") {
    options->input = ReadOptionValue(i, argc, argv);
  } else if (flag == "--output") {
    options->output = ReadOptionValue(i, argc, argv);
  } else if (flag == "--val") {
    options->validation = ReadOptionValue(i, argc, argv);
  } else if (flag == "--batch") {
    options->batch = ParseInt(ReadOptionValue(i, argc, argv), flag);
  } else if (flag == "--epochs") {
    options->epochs = ParseInt(ReadOptionValue(i, argc, argv), flag);
  } else if (flag == "--log-every") {
    options->log_every = ParseInt(ReadOptionValue(i, argc, argv), flag);
  } else if (flag == "--lr") {
    options->learning_rate = ParseFloat(ReadOptionValue(i, argc, argv), flag);
  } else if (flag == "--seed") {
    int seed = ParseInt(ReadOptionValue(i, argc, argv), flag);
    if (seed < 0) {
      throw ArgumentError("seed must be non-negative");
    }
    options->seed = static_cast<std::uint32_t>(seed);
  } else {
    throw ArgumentError("unknown argument: " + flag);
  }
}

void ValidateOptions(const Options &options) {
  if (options.help) {
    return;
  }
  if (options.mode != "train" && options.mode != "eval") {
    throw ArgumentError("mode must be train or eval");
  }
  if (options.input.empty() || options.output.empty()) {
    throw ArgumentError("--input and --output are required");
  }
  if (options.batch <= 0 || options.batch > 65536) {
    throw ArgumentError("batch must be in [1, 65536]");
  }
  if (options.epochs <= 0 || options.log_every <= 0 ||
      options.learning_rate <= 0.0f) {
    throw ArgumentError(
        "epochs, log interval and learning rate must be positive");
  }
  if (options.mode == "eval" && !options.validation.empty()) {
    throw ArgumentError("--val is available only in train mode");
  }
}

Options ParseOptions(int argc, char **argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    ParseOption(i, argc, argv, &options);
  }
  ValidateOptions(options);
  return options;
}

void PrintDeviceInfo() {
  int device = 0;
  int driver_version = 0;
  int runtime_version = 0;
  cudaDeviceProp properties{};
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
  CUDA_CHECK(cudaDriverGetVersion(&driver_version));
  CUDA_CHECK(cudaRuntimeGetVersion(&runtime_version));
  std::cout << "GPU: " << properties.name << '\n';
  std::cout << "CUDA driver/runtime: " << driver_version << "/"
            << runtime_version << '\n';
  std::cout << "cuDNN version: " << cudnnGetVersion() << '\n';
}

float ConstantLoss(const std::vector<float> &values) {
  double mean = 0.0;
  for (float value : values) {
    mean += value;
  }
  mean /= values.size();
  double sum = 0.0;
  for (float value : values) {
    double difference = value - mean;
    sum += difference * difference;
  }
  return static_cast<float>(sum / values.size());
}

void TrainEpoch(lab4::Network &network, const lab4::DataSet &training,
                std::vector<int> *order, std::mt19937 *generator,
                const Options &options) {
  std::shuffle(order->begin(), order->end(), *generator);
  for (std::size_t offset = 0; offset < order->size();
       offset += options.batch) {
    std::size_t count = std::min(static_cast<std::size_t>(options.batch),
                                 order->size() - offset);
    std::vector<float> batch_x(count);
    std::vector<float> batch_y(count);
    for (std::size_t j = 0; j < count; ++j) {
      int source = (*order)[offset + j];
      batch_x[j] = training.x[source];
      batch_y[j] = training.y[source];
    }
    network.TrainBatch(batch_x, batch_y, options.learning_rate);
  }
}

void PrintEpochMetrics(lab4::Network &network, const lab4::DataSet &training,
                       const lab4::DataSet &validation, int epoch) {
  std::cout << "epoch=" << epoch
            << " train_mse=" << network.EvaluateLoss(training.x, training.y);
  if (!validation.x.empty()) {
    std::cout << " val_mse="
              << network.EvaluateLoss(validation.x, validation.y);
  }
  std::cout << '\n';
}

void Train(const Options &options) {
  lab4::DataSet training = lab4::ReadPairs(options.input);
  lab4::DataSet validation;
  if (!options.validation.empty()) {
    validation = lab4::ReadPairs(options.validation);
  }

  lab4::Network network(options.batch, options.seed);
  float initial_loss = network.EvaluateLoss(training.x, training.y);
  float baseline_loss = ConstantLoss(training.y);
  std::vector<int> order(training.x.size());
  std::iota(order.begin(), order.end(), 0);
  std::mt19937 shuffle_generator(options.seed ^ 0x5a17u);
  int batches_per_epoch =
      static_cast<int>((training.x.size() + options.batch - 1) / options.batch);

  std::cout << std::setprecision(7);
  std::cout << "train points=" << training.x.size()
            << " batch=" << options.batch << " epochs=" << options.epochs
            << " batches_per_epoch=" << batches_per_epoch
            << " lr=" << options.learning_rate << " seed=" << options.seed
            << '\n';
  std::cout << "baseline train_mse=" << baseline_loss
            << " initial train_mse=" << initial_loss << '\n';

  auto start = std::chrono::steady_clock::now();
  for (int epoch = 1; epoch <= options.epochs; ++epoch) {
    TrainEpoch(network, training, &order, &shuffle_generator, options);
    if (epoch % options.log_every == 0 || epoch == options.epochs) {
      PrintEpochMetrics(network, training, validation, epoch);
    }
  }
  auto finish = std::chrono::steady_clock::now();

  std::cout << "final train_mse="
            << network.EvaluateLoss(training.x, training.y);
  if (!validation.x.empty()) {
    std::cout << " val_mse="
              << network.EvaluateLoss(validation.x, validation.y);
  }
  std::cout << '\n';
  double elapsed_ms =
      std::chrono::duration<double, std::milli>(finish - start).count();
  std::cout << "training_ms=" << elapsed_ms << '\n';

  lab4::SaveCheckpoint(options.output, network.Parameters(), options.seed);
  std::cout << "checkpoint=" << options.output.string() << '\n';
}

void Evaluate(const Options &options) {
  std::vector<float> input = lab4::ReadValues(options.input);
  std::filesystem::path directory = options.input.parent_path();
  if (directory.empty()) {
    directory = ".";
  }
  std::filesystem::path checkpoint = directory / "model.ckpt";
  std::vector<float> parameters = lab4::LoadCheckpoint(checkpoint);

  int capacity = static_cast<int>(std::min<std::size_t>(256, input.size()));
  lab4::Network network(std::max(1, capacity), 2026);
  network.SetParameters(parameters);
  std::vector<float> prediction = network.Predict(input);
  lab4::WriteValues(options.output, prediction);
  std::cout << "eval points=" << input.size()
            << " checkpoint=" << checkpoint.string() << '\n';
}

}  // namespace

int main(int argc, char **argv) {
  try {
    Options options = ParseOptions(argc, argv);
    if (options.help) {
      PrintHelp();
      return 0;
    }
    PrintDeviceInfo();
    if (options.mode == "train") {
      Train(options);
    } else {
      Evaluate(options);
    }
    return 0;
  } catch (const ArgumentError &error) {
    std::cerr << "Argument error: " << error.what() << '\n';
    return 2;
  } catch (const std::invalid_argument &error) {
    std::cerr << "Input error: " << error.what() << '\n';
    return 2;
  } catch (const std::exception &error) {
    std::cerr << "Runtime error: " << error.what() << '\n';
    return 1;
  }
}
