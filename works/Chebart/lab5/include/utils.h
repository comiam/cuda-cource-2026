#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

constexpr int IMAGE_SIZE = 32;
constexpr int IMAGE_CHANNELS = 3;
constexpr int IMAGE_PIXELS = IMAGE_CHANNELS * IMAGE_SIZE * IMAGE_SIZE;
constexpr int CLASS_COUNT = 100;
constexpr int DEFAULT_EPOCHS = 20;
constexpr int TEST_INTERVAL = 4;
constexpr int DEFAULT_BATCH_SIZE = 128;
constexpr int MAX_BATCH_SIZE = 128;
constexpr int DEFAULT_MICRO_BATCH_SIZE = 32;
constexpr int DEFAULT_BLOCK_SIZE = 128;
constexpr float DEFAULT_LEARNING_RATE = 0.03f;
constexpr std::uint32_t DEFAULT_SEED = 42;

struct Options {
  std::filesystem::path input;
  std::filesystem::path output;
  std::filesystem::path validation;
  std::filesystem::path test;
  std::filesystem::path errors;
  std::filesystem::path experiments;
  bool training = false;
  int epochs = DEFAULT_EPOCHS;
  int batch_size = DEFAULT_BATCH_SIZE;
  int micro_batch_size = DEFAULT_MICRO_BATCH_SIZE;
  int profile_steps = 0;
  float learning_rate = DEFAULT_LEARNING_RATE;
  std::uint32_t seed = DEFAULT_SEED;
};

struct Dataset {
  std::vector<std::uint8_t> h_pixels;
  std::vector<int> h_labels;
};

struct Experiment {
  int block_size;
  int warmups;
  int repeats;
};

struct RunTimes {
  double training_ms = 0.0;
  std::size_t updates = 0;
};

struct StepEvents {
  cudaEvent_t upload = nullptr;
  cudaEvent_t forward = nullptr;
  cudaEvent_t backward = nullptr;
  cudaEvent_t update = nullptr;
  cudaEvent_t stop = nullptr;
};

struct StepTimes {
  double prepare_ms;
  double wall_ms;
  double upload_ms;
  double forward_ms;
  double backward_ms;
  double update_ms;
};

void PrintHelp();
Options ParseOptions(int argc, char** argv);
void CheckOutputPaths(const Options& options);
Dataset ReadDataset(const std::filesystem::path& path);
std::vector<float> ReadCheckpoint(const std::filesystem::path& path,
                                  int parameter_count);
void WriteCheckpoint(const std::filesystem::path& path,
                     const std::vector<float>& parameters);
void WriteIndices(const std::filesystem::path& path,
                  const std::vector<int>& indices);
std::vector<Experiment> ReadExperiments(const std::filesystem::path& path);
void PrintStatistics(const Experiment& experiment,
                     const std::vector<RunTimes>& samples);
void CreateStepEvents(StepEvents& events);
void DestroyStepEvents(const StepEvents& events);
void RecordStepEvent(cudaEvent_t event, cudaStream_t stream);
void AddPartTimes(StepTimes& step, const StepEvents& events, double prepare_ms);
void PrintStepProfile(const std::vector<StepTimes>& samples);
void PushRange(const char* name);
void PopRange();
void CheckCuda(cudaError_t status, const char* operation);
void CheckCublas(cublasStatus_t status, const char* operation);
void CheckCudnn(cudnnStatus_t status, const char* operation);
