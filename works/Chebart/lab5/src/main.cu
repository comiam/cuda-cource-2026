#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>
#include <numeric>
#include <random>
#include <ratio>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "batch.h"
#include "kernels.h"
#include "model.h"
#include "scan.h"
#include "utils.h"

#ifndef LAB5_CPU_NORMALIZATION
#define LAB5_CPU_NORMALIZATION 0
#endif

namespace {

using Clock = std::chrono::steady_clock;

struct TrainingData {
  Dataset train;
  Dataset validation;
  Dataset test;
};

struct Evaluation {
  std::vector<int> h_predictions;
  Compaction errors;
  BatchMetrics metrics{};
};

struct StepProfile {
  int remaining;
  int warmups = 8;
  StepEvents events{};
  std::vector<StepTimes> samples;
};

struct TrainingRandom {
  std::mt19937 order;
  std::mt19937 flip;
  std::mt19937 crop;
};

int BatchCapacity(const Options& options, std::size_t count) {
  return std::min<std::size_t>(
      count, std::min(options.micro_batch_size, options.batch_size));
}

void ResetMetrics(const Cnn& model, const Batch& batch) {
  CheckCuda(
      cudaMemsetAsync(batch.d_metrics, 0, sizeof(BatchMetrics), model.stream),
      "reset metrics");
}

BatchMetrics ReadMetrics(const Cnn& model, const Batch& batch) {
  BatchMetrics metrics{};
  CheckCuda(cudaMemcpyAsync(&metrics, batch.d_metrics, sizeof(metrics),
                            cudaMemcpyDeviceToHost, model.stream),
            "read metrics");
  CheckCuda(cudaStreamSynchronize(model.stream), "wait for metrics");
  if (!std::isfinite(metrics.loss_sum)) {
    throw std::runtime_error("Nonfinite loss");
  }
  return metrics;
}

void PrintMetrics(const char* name, const BatchMetrics& metrics,
                  std::size_t count) {
  std::cout << name << "_loss=" << metrics.loss_sum / count << ' ' << name
            << "_top1=" << static_cast<double>(metrics.correct) / count;
}

void ForwardLoss(Cnn& model, Batch& batch, int batch_size, int block_size,
                 int effective_size, int* d_error_mask) {
  PushRange("forward and loss");
  const float* d_logits = model.Forward(batch.d_inputs, batch_size, block_size);
  float* d_logit_gradients =
      effective_size > 0 ? model.classifier_output.d_output_gradient : nullptr;
  SoftmaxCrossEntropy<<<batch_size, ROW_BLOCK_SIZE, 0, model.stream>>>(
      d_logits, batch.d_labels, nullptr, d_logit_gradients, batch.d_predictions,
      d_error_mask, batch.d_metrics, effective_size);
  CheckCuda(cudaGetLastError(), "softmax cross-entropy");
  PopRange();
}

void RunTrainingPart(Cnn& model, Batch& batch, int size, int block_size,
                     int effective_size, bool accumulate, float rate,
                     const StepEvents& events) {
  RecordStepEvent(events.upload, model.stream);
  UploadBatch(batch, size, block_size, model.stream);

  RecordStepEvent(events.forward, model.stream);
  ForwardLoss(model, batch, size, block_size, effective_size, nullptr);

  RecordStepEvent(events.backward, model.stream);
  PushRange("backward");
  model.Backward(batch.d_inputs, size, block_size, accumulate);
  PopRange();

  RecordStepEvent(events.update, model.stream);
  if (rate > 0.0f) {
    PushRange("SGD update");
    SgdStep(model, rate, block_size);
    PopRange();
  }
  RecordStepEvent(events.stop, model.stream);

  // Закреплённый хостовый буфер можно заполнить заново после H2D и шага.
  CheckCuda(cudaStreamSynchronize(model.stream), "wait for training step");
}

void ChooseCrops(Augmentation* h_crops, int size, TrainingRandom& random) {
  std::uniform_int_distribution<int> offset(0, 2 * CROP_PADDING);
  std::bernoulli_distribution flip(0.5);
  for (int item = 0; item < size; ++item) {
    h_crops[item] = {offset(random.crop), offset(random.crop),
                     flip(random.flip)};
  }
}

void TrainBatch(Cnn& model, Batch& batch, const Dataset& data,
                const int* h_order, const Options& options, int block_size,
                int size, TrainingRandom& random, StepProfile& profile) {
  using Milliseconds = std::chrono::duration<double, std::milli>;
  StepTimes times{};
  const bool sample = profile.remaining > 0 && profile.warmups == 0;
  const auto start = sample ? Clock::now() : Clock::time_point{};

  // Пустые события отключают измерения, в том числе во время прогрева.
  const StepEvents events = sample ? profile.events : StepEvents{};

  const int capacity = BatchCapacity(options, size);
  Augmentation h_crops[MAX_BATCH_SIZE];

  for (int offset = 0; offset < size; offset += capacity) {
    const int part = std::min(capacity, size - offset);
    const auto part_start = sample ? Clock::now() : Clock::time_point{};
    ChooseCrops(h_crops, part, random);
    StageBatch(batch, data, h_order, offset, part, h_crops);
    const double prepare_ms =
        sample ? Milliseconds(Clock::now() - part_start).count() : 0.0;

    // Например, для частей 32 + 32 + 8 делитель всегда равен 72.
    // Первая часть записывает градиенты, остальные прибавляют свои.
    // Только последняя часть обновляет веса.
    const float rate = offset + part == size ? options.learning_rate : 0.0f;
    RunTrainingPart(model, batch, part, block_size, size, offset != 0, rate,
                    events);
    if (sample) {
      AddPartTimes(times, events, prepare_ms);
    }
  }

  if (sample) {
    times.wall_ms = Milliseconds(Clock::now() - start).count();
    profile.samples.push_back(times);
    --profile.remaining;
  } else if (profile.warmups > 0) {
    --profile.warmups;
  }
}

std::size_t TrainEpoch(Cnn& model, Batch& batch, const Dataset& data,
                       const std::vector<int>& h_order, const Options& options,
                       int block_size, TrainingRandom& random,
                       StepProfile& profile) {
  ResetMetrics(model, batch);
  const int count = data.h_labels.size();
  std::size_t updates = 0;
  for (int offset = 0; offset < count; offset += options.batch_size) {
    const int size = std::min(options.batch_size, count - offset);
    PushRange("training step");
    TrainBatch(model, batch, data, h_order.data() + offset, options, block_size,
               size, random, profile);
    PopRange();
    ++updates;
  }
  return updates;
}

Evaluation Evaluate(Cnn& model, Batch& batch, const Dataset& data,
                    int batch_capacity, int block_size,
                    bool collect_predictions) {
  Evaluation result;
  const int count = data.h_labels.size();
  int* d_error_mask = nullptr;
  if (collect_predictions) {
    result.h_predictions.resize(count);
    CheckCuda(cudaMalloc(&d_error_mask, count * sizeof(int)),
              "allocate error mask");
  }

  ResetMetrics(model, batch);
  for (int offset = 0; offset < count; offset += batch_capacity) {
    const int size = std::min(batch_capacity, count - offset);
    StageBatch(batch, data, nullptr, offset, size);
    UploadBatch(batch, size, block_size, model.stream);
    int* d_batch_mask = collect_predictions ? d_error_mask + offset : nullptr;
    ForwardLoss(model, batch, size, block_size, 0, d_batch_mask);
    if (collect_predictions) {
      CheckCuda(cudaMemcpyAsync(result.h_predictions.data() + offset,
                                batch.d_predictions, size * sizeof(int),
                                cudaMemcpyDeviceToHost, model.stream),
                "download predictions");
    }
    CheckCuda(cudaStreamSynchronize(model.stream), "wait for evaluation step");
  }

  result.metrics = ReadMetrics(model, batch);
  if (collect_predictions) {
    result.errors = CompactErrors(d_error_mask, count);
    cudaFree(d_error_mask);
  }
  return result;
}

void PrintEpochScores(Cnn& model, Batch& batch, const TrainingData& data,
                      const BatchMetrics& online, int capacity, int block_size,
                      bool test_due) {
  if (data.validation.h_labels.empty()) {
    PrintMetrics("train_aug", online, data.train.h_labels.size());
  } else {
    const auto train =
        Evaluate(model, batch, data.train, capacity, block_size, false);
    PrintMetrics("train", train.metrics, data.train.h_labels.size());

    const auto validation =
        Evaluate(model, batch, data.validation, capacity, block_size, false);
    std::cout << ' ';
    PrintMetrics("validation", validation.metrics,
                 data.validation.h_labels.size());
  }

  if (test_due && !data.test.h_labels.empty()) {
    const auto test =
        Evaluate(model, batch, data.test, capacity, block_size, false);
    std::cout << ' ';
    PrintMetrics("test", test.metrics, data.test.h_labels.size());
  }
}

void PrintTrainingSummary(const RunTimes& times, std::size_t gpu_bytes,
                          int capacity) {
  std::cout << "training_ms=" << times.training_ms
            << " updates=" << times.updates
            << " step_ms=" << times.training_ms / times.updates
            << " allocated_gpu_bytes=" << gpu_bytes
            << " micro_batch_size=" << capacity << '\n';
}

RunTimes RunOnce(const Options& options, const TrainingData& data,
                 int block_size, bool report) {
  Cnn model = MakeModel();
  const int capacity = BatchCapacity(
      options,
      std::max({data.train.h_labels.size(), data.validation.h_labels.size(),
                data.test.h_labels.size()}));
  PrepareModel(model, InitializeParameters(model, options.seed), capacity,
               true);
  Batch batch;
  PrepareBatch(batch, capacity, LAB5_CPU_NORMALIZATION);

  TrainingRandom random{std::mt19937(options.seed), std::mt19937(43),
                        std::mt19937(44)};
  std::vector<int> h_order(data.train.h_labels.size());
  std::iota(h_order.begin(), h_order.end(), 0);

  RunTimes times;
  StepProfile profile{report ? options.profile_steps : 0};
  if (profile.remaining > 0) {
    CreateStepEvents(profile.events);
  }

  for (int epoch = 0; epoch < options.epochs; ++epoch) {
    std::shuffle(h_order.begin(), h_order.end(), random.order);
    const auto start = Clock::now();
    times.updates += TrainEpoch(model, batch, data.train, h_order, options,
                                block_size, random, profile);
    const auto metrics = ReadMetrics(model, batch);
    const double epoch_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    times.training_ms += epoch_ms;

    if (report) {
      const int completed = epoch + 1;
      const bool test_due =
          completed % TEST_INTERVAL == 0 || completed == options.epochs;
      std::cout << "epoch=" << completed << " lr=" << options.learning_rate
                << " epoch_ms=" << epoch_ms << ' ';
      PrintEpochScores(model, batch, data, metrics, capacity, block_size,
                       test_due);
      std::cout << std::endl;
    }
  }

  if (report) {
    WriteCheckpoint(options.output, DownloadParameters(model));
    PrintTrainingSummary(times, model.gpu_bytes + batch.gpu_bytes, capacity);
  }

  if (profile.events.upload != nullptr) {
    PrintStepProfile(profile.samples);
    DestroyStepEvents(profile.events);
  }

  ReleaseBatch(batch);
  ReleaseModel(model);
  return times;
}

void RunEvaluation(const Options& options, const Dataset& data) {
  Cnn model = MakeModel();
  const auto h_parameters = ReadCheckpoint(
      options.input.parent_path() / "model.ckpt", model.parameter_count);
  const int capacity = BatchCapacity(options, data.h_labels.size());
  PrepareModel(model, h_parameters, capacity, false);
  Batch batch;
  PrepareBatch(batch, capacity, LAB5_CPU_NORMALIZATION);

  const Evaluation result =
      Evaluate(model, batch, data, capacity, DEFAULT_BLOCK_SIZE, true);
  WriteIndices(options.output, result.h_predictions);
  if (!options.errors.empty()) {
    WriteIndices(options.errors, result.errors.h_indices);
  }
  PrintMetrics("eval", result.metrics, data.h_labels.size());
  std::cout << " errors=" << result.errors.h_indices.size()
            << " scan_gpu_ms=" << result.errors.gpu_ms
            << " model_batch_gpu_bytes=" << model.gpu_bytes + batch.gpu_bytes
            << '\n';

  ReleaseBatch(batch);
  ReleaseModel(model);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
      PrintHelp();
      return 0;
    }

    const Options options = ParseOptions(argc, argv);
    CheckOutputPaths(options);

    if (!options.training) {
      RunEvaluation(options, ReadDataset(options.input));
      return 0;
    }

    TrainingData data;
    data.train = ReadDataset(options.input);
    if (!options.validation.empty()) {
      data.validation = ReadDataset(options.validation);
    }
    if (!options.test.empty()) {
      data.test = ReadDataset(options.test);
    }

    std::vector<Experiment> experiments;
    if (!options.experiments.empty()) {
      experiments = ReadExperiments(options.experiments);
    }

    RunOnce(options, data, DEFAULT_BLOCK_SIZE, true);

    for (const Experiment& experiment : experiments) {
      for (int repeat = 0; repeat < experiment.warmups; ++repeat) {
        RunOnce(options, data, experiment.block_size, false);
      }

      std::vector<RunTimes> samples;
      for (int repeat = 0; repeat < experiment.repeats; ++repeat) {
        samples.push_back(RunOnce(options, data, experiment.block_size, false));
      }
      PrintStatistics(experiment, samples);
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
