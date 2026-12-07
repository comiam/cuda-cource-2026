/**
 * @file train.h
 * @brief Mini-batch SGD loop over a training set.
 */

#ifndef LAB4_MODES_TRAIN_H
#define LAB4_MODES_TRAIN_H

#include <cuda_runtime.h>

#include <cstdint>
#include <random>
#include <vector>

#include "kernels/mlp.h"
#include "utils/cuda_utils.h"
#include "utils/data_io.h"

namespace lab4 {

/** How an epoch is sent to the GPU. */
enum class Loop {
  Copy,      // copy every batch to the GPU, read its loss right after the step
  Resident,  // data on the GPU, losses stay there until the epoch log
  Graph      // as Resident, but the epoch is one CUDA graph launch
};

constexpr Loop all_loops[] = {Loop::Copy, Loop::Resident, Loop::Graph};

const char* LoopName(Loop loop);

constexpr int default_batch = 32;
constexpr int default_steps = 30000;
constexpr float default_lr = 0.1f;
constexpr std::uint32_t default_seed = 2026;

struct TrainConfig {
  int batch = default_batch;
  int steps = default_steps;  // minimum number of updates, whole epochs
  float lr = default_lr;
  std::uint32_t seed = default_seed;
  Loop loop = Loop::Graph;
};

/**
 * Trains one network on a fixed training set. Every epoch shuffles the set
 * (std::mt19937 with the config seed) and runs ceil(N / batch) updates; the
 * last batch of an epoch has N % batch rows when N is not a multiple of the
 * batch size.
 */
class Trainer {
 public:
  Trainer(const Points& train, const TrainConfig& config);
  ~Trainer();

  Trainer(const Trainer&) = delete;
  Trainer& operator=(const Trainer&) = delete;

  int BatchesPerEpoch() const { return batches_; }
  /** Epochs needed for at least config.steps updates. */
  int Epochs() const;

  /** Queues one epoch on the GPU. Returns before it finishes. */
  void RunEpoch();
  /** Waits for the GPU and returns the mean MSE of the last epoch's batches. */
  double LastEpochLoss();
  /** MSE of the current network on a set of points, original x units. */
  double Mse(const Points& points);
  void Synchronize();

  Checkpoint Result();

 private:
  void Shuffle();
  void EnqueueSteps(const float* d_x, const float* d_y);
  void RunCopyEpoch();
  void RunGraphEpoch();

  TrainConfig config_;
  int count_ = 0;
  int batches_ = 0;
  int epochs_done_ = 0;
  float x_mean_ = 0.0f;
  float x_scale_ = 1.0f;

  std::vector<float> x_;  // normalized inputs, original order
  std::vector<float> y_;
  std::vector<int> order_;
  std::vector<float> shuffled_x_;
  std::vector<float> shuffled_y_;
  std::vector<float> copy_losses_;  // Loop::Copy reads every loss here
  std::mt19937 rng_;

  Mlp mlp_;
  DeviceFloats d_x_;  // shuffled set of the current epoch
  DeviceFloats d_y_;
  DeviceFloats d_losses_;  // MSE of every batch of the epoch
  DeviceFloats d_eval_loss_;
  cudaGraph_t graph_ = nullptr;
  cudaGraphExec_t graph_exec_ = nullptr;
};

}  // namespace lab4

#endif  // LAB4_MODES_TRAIN_H
