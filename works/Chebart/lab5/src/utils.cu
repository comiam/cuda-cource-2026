#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iostream>
#include <istream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "utils.h"

#ifdef LAB5_NVTX
#include <nvtx3/nvToolsExt.h>
#endif

namespace {

constexpr char CHECKPOINT_MAGIC[] = "lab5-cnn-fp32-v2";
constexpr int COARSE_CLASSES = 20;
constexpr std::uintmax_t RECORD_BYTES = IMAGE_PIXELS + 2;

std::string_view OptionValue(int argc, char** argv, int idx) {
  if (idx + 1 == argc || std::string_view(argv[idx + 1]).empty() ||
      std::string_view(argv[idx + 1]).substr(0, 2) == "--") {
    throw std::invalid_argument("Missing value for " + std::string(argv[idx]));
  }
  return argv[idx + 1];
}

std::uint32_t ParseUint(std::string_view value, std::uint32_t minimum,
                        std::uint32_t maximum) {
  std::uint32_t number = 0;
  const auto parsed =
      std::from_chars(value.data(), value.data() + value.size(), number);
  if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
      number < minimum || number > maximum) {
    throw std::invalid_argument("Integer out of range: " + std::string(value));
  }
  return number;
}

float ParseRate(std::string_view value) {
  std::istringstream input{std::string(value)};
  float rate = 0.0f;
  if (!(input >> rate) || !input.eof() || !std::isfinite(rate) ||
      rate < std::numeric_limits<float>::min()) {
    throw std::invalid_argument("Expected a finite positive learning rate");
  }
  return rate;
}

void ParseTrainingOption(Options& options, std::string_view key,
                         std::string_view value) {
  if (key == "--epochs") {
    options.epochs = ParseUint(value, 1, std::numeric_limits<int>::max() / 4);
  } else if (key == "--learning-rate") {
    options.learning_rate = ParseRate(value);
  } else if (key == "--seed") {
    options.seed =
        ParseUint(value, 0, std::numeric_limits<std::uint32_t>::max());
  } else if (key == "--profile-steps") {
    options.profile_steps = ParseUint(value, 1, 100000);
  } else if (key == "--validation") {
    options.validation = value;
  } else if (key == "--test") {
    options.test = value;
  } else if (key == "--experiments") {
    options.experiments = value;
  } else {
    throw std::invalid_argument("Unknown option: " + std::string(key));
  }
}

bool FiniteParameters(const std::vector<float>& values) {
  return std::all_of(values.begin(), values.end(),
                     [](float value) { return std::isfinite(value); });
}

void RequireDistinct(const std::filesystem::path& output,
                     const std::filesystem::path& source) {
  std::error_code error;
  if (std::filesystem::equivalent(output, source, error)) {
    throw std::runtime_error("Output aliases " + source.string());
  }
  std::error_code source_error;
  const auto canonical_output =
      std::filesystem::weakly_canonical(output, error);
  const auto canonical_source =
      std::filesystem::weakly_canonical(source, source_error);
  if (!error && !source_error && canonical_output == canonical_source) {
    throw std::runtime_error("Output aliases " + source.string());
  }
}

void CheckWritten(std::ofstream& output, const std::filesystem::path& path) {
  output.close();
  if (!output) {
    throw std::runtime_error("Cannot write " + path.string());
  }
}

double EventTime(cudaEvent_t start, cudaEvent_t stop, const char* operation) {
  float milliseconds = 0.0f;
  CheckCuda(cudaEventElapsedTime(&milliseconds, start, stop), operation);
  return milliseconds;
}

}  // namespace

void PrintHelp() {
  std::cout
      << "Usage: submission --input FILE --output FILE [--mode train|eval]\n"
         "Input: nonempty CIFAR-100 binary, 3074 bytes per record "
         "(coarse, fine, RGB).\n"
         "train: save FP32 weights to --output after training from scratch.\n"
         "eval (default): load model.ckpt beside --input and write one class "
         "per line.\n"
         "Both: --batch-size N (128), --micro-batch-size N (32), max 128.\n"
         "Train: --epochs N (20), --learning-rate RATE ("
      << DEFAULT_LEARNING_RATE
      << "), --seed N (42),\n"
         "       --validation FILE, --test FILE (every "
      << TEST_INTERVAL
      << " epochs and at the end),\n"
         "       --experiments FILE (block_size warmups "
         "repeats), --profile-steps N.\n"
         "Eval: --errors FILE writes zero-based error indices.\n";
}

Options ParseOptions(int argc, char** argv) {
  Options options;
  bool has_training_options = false;
  for (int idx = 1; idx < argc; idx += 2) {
    const std::string_view key = argv[idx];
    const std::string_view value = OptionValue(argc, argv, idx);
    if (key == "--input") {
      options.input = value;
    } else if (key == "--output") {
      options.output = value;
    } else if (key == "--mode") {
      if (value != "train" && value != "eval") {
        throw std::invalid_argument("Mode must be train or eval");
      }
      options.training = value == "train";
    } else if (key == "--batch-size") {
      options.batch_size = ParseUint(value, 1, MAX_BATCH_SIZE);
    } else if (key == "--micro-batch-size") {
      options.micro_batch_size = ParseUint(value, 1, MAX_BATCH_SIZE);
    } else if (key == "--errors") {
      options.errors = value;
    } else {
      ParseTrainingOption(options, key, value);
      has_training_options = true;
    }
  }

  if (options.input.empty() || options.output.empty()) {
    throw std::invalid_argument("--input and --output are required");
  }
  if ((options.training && !options.errors.empty()) ||
      (!options.training && has_training_options)) {
    throw std::invalid_argument("Option unavailable in this mode");
  }
  return options;
}

void CheckOutputPaths(const Options& options) {
  RequireDistinct(options.output, options.input);
  if (options.training) {
    if (!options.validation.empty()) {
      RequireDistinct(options.output, options.validation);
    }
    if (!options.test.empty()) {
      RequireDistinct(options.output, options.test);
    }
    if (!options.experiments.empty()) {
      RequireDistinct(options.output, options.experiments);
    }
    if (std::filesystem::is_symlink(options.output) ||
        (std::filesystem::exists(options.output) &&
         (!std::filesystem::is_regular_file(options.output) ||
          std::filesystem::hard_link_count(options.output) != 1))) {
      throw std::runtime_error(
          "Checkpoint output must be a regular file with one link");
    }
    return;
  }

  const auto checkpoint = options.input.parent_path() / "model.ckpt";
  RequireDistinct(options.output, checkpoint);
  if (!options.errors.empty()) {
    RequireDistinct(options.errors, options.input);
    RequireDistinct(options.errors, checkpoint);
    RequireDistinct(options.errors, options.output);
  }
}

Dataset ReadDataset(const std::filesystem::path& path) {
  std::error_code error;
  const auto bytes = std::filesystem::file_size(path, error);
  if (error || bytes == 0 || bytes % RECORD_BYTES != 0 ||
      bytes / RECORD_BYTES > std::numeric_limits<int>::max()) {
    throw std::invalid_argument("Invalid CIFAR-100 file size: " +
                                path.string());
  }
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::invalid_argument("Cannot read " + path.string());
  }

  Dataset dataset;
  const std::size_t count = bytes / RECORD_BYTES;
  dataset.h_pixels.resize(count * IMAGE_PIXELS);
  dataset.h_labels.resize(count);
  for (std::size_t idx = 0; idx < count; ++idx) {
    const int coarse = input.get();
    const int fine = input.get();
    if (coarse < 0 || coarse >= COARSE_CLASSES || fine < 0 ||
        fine >= CLASS_COUNT ||
        !input.read(reinterpret_cast<char*>(dataset.h_pixels.data() +
                                            idx * IMAGE_PIXELS),
                    IMAGE_PIXELS)) {
      throw std::invalid_argument("Invalid CIFAR-100 record " +
                                  std::to_string(idx) + " in " + path.string());
    }
    dataset.h_labels[idx] = fine;
  }
  if (input.peek() != std::char_traits<char>::eof() || input.bad()) {
    throw std::invalid_argument("Invalid CIFAR-100 input: " + path.string());
  }
  return dataset;
}

std::vector<float> ReadCheckpoint(const std::filesystem::path& path,
                                  int parameter_count) {
  std::ifstream input(path, std::ios::binary);
  std::array<char, sizeof(CHECKPOINT_MAGIC)> magic{};
  std::vector<float> parameters(parameter_count);
  if (!input.read(magic.data(), magic.size()) ||
      !std::equal(magic.begin(), magic.end(), CHECKPOINT_MAGIC) ||
      !input.read(reinterpret_cast<char*>(parameters.data()),
                  parameters.size() * sizeof(float)) ||
      input.peek() != std::char_traits<char>::eof() || input.bad() ||
      !FiniteParameters(parameters)) {
    throw std::invalid_argument("Invalid checkpoint: " + path.string());
  }
  return parameters;
}

void WriteCheckpoint(const std::filesystem::path& path,
                     const std::vector<float>& parameters) {
  if (!FiniteParameters(parameters)) {
    throw std::runtime_error("Nonfinite parameters");
  }
  std::ofstream output(path, std::ios::binary);
  output.write(CHECKPOINT_MAGIC, sizeof(CHECKPOINT_MAGIC));
  output.write(reinterpret_cast<const char*>(parameters.data()),
               parameters.size() * sizeof(float));
  CheckWritten(output, path);
}

void WriteIndices(const std::filesystem::path& path,
                  const std::vector<int>& indices) {
  std::ofstream output(path);
  for (const int index : indices) {
    output << index << '\n';
  }
  CheckWritten(output, path);
}

std::vector<Experiment> ReadExperiments(const std::filesystem::path& path) {
  std::ifstream input(path);
  std::vector<Experiment> experiments;
  std::string line;
  while (std::getline(input, line)) {
    std::istringstream fields(line.substr(0, line.find('#')));
    fields >> std::ws;
    if (fields.eof()) {
      continue;
    }

    Experiment experiment{};
    std::string extra;
    if (!(fields >> experiment.block_size >> experiment.warmups >>
          experiment.repeats) ||
        fields >> extra || experiment.block_size < 1 ||
        experiment.block_size > 1024 || experiment.warmups < 0 ||
        experiment.repeats <= 0) {
      throw std::invalid_argument("Invalid experiment in " + path.string());
    }
    experiments.push_back(experiment);
  }
  if (input.bad() || experiments.empty()) {
    throw std::invalid_argument("Empty or unreadable experiments: " +
                                path.string());
  }
  return experiments;
}

void PrintStatistics(const Experiment& experiment,
                     const std::vector<RunTimes>& samples) {
  std::vector<double> step_times;
  for (const RunTimes& sample : samples) {
    step_times.push_back(sample.training_ms / sample.updates);
  }
  std::sort(step_times.begin(), step_times.end());
  const std::size_t middle = step_times.size() / 2;
  const double median =
      (step_times[middle] + step_times[(step_times.size() - 1) / 2]) / 2;
  std::cout << "experiment block_size=" << experiment.block_size
            << " repeats=" << experiment.repeats
            << " step_min_ms=" << step_times.front()
            << " step_median_ms=" << median
            << " step_max_ms=" << step_times.back() << '\n';
}

void CreateStepEvents(StepEvents& events) {
  for (auto* event : {&events.upload, &events.forward, &events.backward,
                      &events.update, &events.stop}) {
    CheckCuda(cudaEventCreate(event), "create step profile event");
  }
}

void DestroyStepEvents(const StepEvents& events) {
  for (const auto event : {events.upload, events.forward, events.backward,
                           events.update, events.stop}) {
    cudaEventDestroy(event);
  }
}

void RecordStepEvent(cudaEvent_t event, cudaStream_t stream) {
  if (event != nullptr) {
    CheckCuda(cudaEventRecord(event, stream), "record step event");
  }
}

void AddPartTimes(StepTimes& step, const StepEvents& events,
                  double prepare_ms) {
  step.prepare_ms += prepare_ms;
  step.upload_ms +=
      EventTime(events.upload, events.forward, "measure H2D and normalization");
  step.forward_ms +=
      EventTime(events.forward, events.backward, "measure forward");
  step.backward_ms +=
      EventTime(events.backward, events.update, "measure backward");
  step.update_ms += EventTime(events.update, events.stop, "measure update");
}

void PrintStepProfile(const std::vector<StepTimes>& samples) {
  if (samples.empty()) {
    return;
  }
  const auto median = [&samples](double StepTimes::*member) {
    std::vector<double> sorted;
    for (const StepTimes& sample : samples) {
      sorted.push_back(sample.*member);
    }
    std::sort(sorted.begin(), sorted.end());
    return (sorted[sorted.size() / 2] + sorted[(sorted.size() - 1) / 2]) / 2;
  };
  std::cout << "step_profile samples=" << samples.size()
            << " prepare_cpu_ms=" << median(&StepTimes::prepare_ms)
            << " h2d_normalize_ms=" << median(&StepTimes::upload_ms)
            << " forward_ms=" << median(&StepTimes::forward_ms)
            << " backward_ms=" << median(&StepTimes::backward_ms)
            << " update_ms=" << median(&StepTimes::update_ms)
            << " wall_ms=" << median(&StepTimes::wall_ms) << '\n';
}

void PushRange(const char* name) {
#ifdef LAB5_NVTX
  nvtxRangePushA(name);
#else
  (void)name;
#endif
}

void PopRange() {
#ifdef LAB5_NVTX
  nvtxRangePop();
#endif
}

void CheckCuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

void CheckCublas(cublasStatus_t status, const char* operation) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(operation) + ": cuBLAS status " +
                             std::to_string(status));
  }
}

void CheckCudnn(cudnnStatus_t status, const char* operation) {
  if (status != CUDNN_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudnnGetErrorString(status));
  }
}
