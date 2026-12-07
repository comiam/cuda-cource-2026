/**
 * @file train.cu
 * @brief Mini-batch SGD loop and evaluation of the network during training.
 */

#include "modes/train.h"

// Standard library and the remaining project headers.
#include <algorithm>
#include <cmath>
#include <numeric>

#include "modes/eval.h"

namespace lab4 {
namespace {

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------

float Mean(const std::vector<float>& values) {
  const double sum = std::accumulate(values.begin(), values.end(), 0.0);
  return static_cast<float>(sum / static_cast<double>(values.size()));
}

// Standard deviation, 1 for a constant input so that scaling stays defined.
float ScaleOf(const std::vector<float>& values, float mean) {
  double sum = 0.0;
  for (const float value : values) {
    sum += (value - mean) * static_cast<double>(value - mean);
  }
  const double std_dev = std::sqrt(sum / static_cast<double>(values.size()));
  return std_dev > 0.0 ? static_cast<float>(std_dev) : 1.0f;
}

int Capacity(int batch) { return std::max(batch, eval_chunk); }

}  // namespace

const char* LoopName(Loop loop) {
  switch (loop) {
    case Loop::Copy:
      return "copy";
    case Loop::Resident:
      return "resident";
    case Loop::Graph:
      return "graph";
  }
  return "unknown";
}

// ---------------------------------------------------------------------------
// Trainer
// ---------------------------------------------------------------------------

Trainer::Trainer(const Points& train, const TrainConfig& config)
    : config_(config),
      count_(static_cast<int>(train.x.size())),
      batches_((count_ + config.batch - 1) / config.batch),
      x_mean_(Mean(train.x)),
      x_scale_(ScaleOf(train.x, x_mean_)),
      x_(Normalize(train.x, x_mean_, x_scale_)),
      y_(train.y),
      order_(count_),
      shuffled_x_(count_),
      shuffled_y_(count_),
      copy_losses_(batches_),
      rng_(config.seed),
      mlp_(Capacity(config.batch)),
      d_x_(count_),
      d_y_(count_),
      d_losses_(batches_),
      d_eval_loss_(1) {
  std::iota(order_.begin(), order_.end(), 0);
  mlp_.SetParams(InitParams(config.seed));
}

Trainer::~Trainer() {
  if (graph_exec_ != nullptr) {
    cudaGraphExecDestroy(graph_exec_);
  }
  if (graph_ != nullptr) {
    cudaGraphDestroy(graph_);
  }
}

int Trainer::Epochs() const {
  return std::max(1, (config_.steps + batches_ - 1) / batches_);
}

void Trainer::Shuffle() {
  std::shuffle(order_.begin(), order_.end(), rng_);
  for (int i = 0; i < count_; ++i) {
    shuffled_x_[i] = x_[order_[i]];
    shuffled_y_[i] = y_[order_[i]];
  }
}

// All updates of one epoch over the shuffled set already on the GPU.
void Trainer::EnqueueSteps(const float* d_x, const float* d_y) {
  for (int b = 0; b < batches_; ++b) {
    const int offset = b * config_.batch;
    const int rows = std::min(config_.batch, count_ - offset);
    mlp_.TrainStep(d_x + offset, d_y + offset, rows, config_.lr,
                   d_losses_.Get() + b);
  }
}

// Baseline: every batch goes to the GPU on its own and its loss comes back
// right away, which waits for the step to finish.
void Trainer::RunCopyEpoch() {
  const cudaStream_t stream = mlp_.Stream();
  for (int b = 0; b < batches_; ++b) {
    const int offset = b * config_.batch;
    const int rows = std::min(config_.batch, count_ - offset);
    const std::size_t bytes = rows * sizeof(float);
    CUDA_CHECK(cudaMemcpyAsync(d_x_.Get() + offset, &shuffled_x_[offset], bytes,
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_y_.Get() + offset, &shuffled_y_[offset], bytes,
                               cudaMemcpyHostToDevice, stream));
    mlp_.TrainStep(d_x_.Get() + offset, d_y_.Get() + offset, rows, config_.lr,
                   d_losses_.Get() + b);
    CUDA_CHECK(cudaMemcpyAsync(&copy_losses_[b], d_losses_.Get() + b,
                               sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
}

// The first epoch runs eagerly, which also lets cuBLAS and cuDNN finish their
// lazy setup; the second one is captured into a graph and replayed after.
void Trainer::RunGraphEpoch() {
  if (epochs_done_ == 0) {
    EnqueueSteps(d_x_.Get(), d_y_.Get());
    return;
  }
  if (graph_exec_ == nullptr) {
    const cudaStream_t stream = mlp_.Stream();
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    EnqueueSteps(d_x_.Get(), d_y_.Get());
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph_));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec_, graph_, 0));
  }
  CUDA_CHECK(cudaGraphLaunch(graph_exec_, mlp_.Stream()));
}

void Trainer::RunEpoch() {
  Shuffle();
  if (config_.loop == Loop::Copy) {
    RunCopyEpoch();
  } else {
    d_x_.CopyFromHost(shuffled_x_, mlp_.Stream());
    d_y_.CopyFromHost(shuffled_y_, mlp_.Stream());
    if (config_.loop == Loop::Graph) {
      RunGraphEpoch();
    } else {
      EnqueueSteps(d_x_.Get(), d_y_.Get());
    }
  }
  ++epochs_done_;
}

double Trainer::LastEpochLoss() {
  const std::vector<float> losses =
      config_.loop == Loop::Copy
          ? copy_losses_
          : d_losses_.CopyToHost(batches_, mlp_.Stream());
  // Batch MSEs weighted by batch size give the mean over the epoch.
  double sum = 0.0;
  for (int b = 0; b < batches_; ++b) {
    const int rows = std::min(config_.batch, count_ - b * config_.batch);
    sum += static_cast<double>(losses[b]) * rows;
  }
  return sum / count_;
}

double Trainer::Mse(const Points& points) {
  const int n = static_cast<int>(points.x.size());
  const cudaStream_t stream = mlp_.Stream();
  DeviceFloats d_x(n);
  DeviceFloats d_y(n);
  d_x.CopyFromHost(Normalize(points.x, x_mean_, x_scale_), stream);
  d_y.CopyFromHost(points.y, stream);
  double sum = 0.0;
  for (int offset = 0; offset < n; offset += mlp_.Capacity()) {
    const int rows = std::min(mlp_.Capacity(), n - offset);
    mlp_.Forward(d_x.Get() + offset, rows);
    mlp_.Loss(d_y.Get() + offset, rows, d_eval_loss_.Get());
    sum += static_cast<double>(d_eval_loss_.CopyToHost(1, stream)[0]) * rows;
  }
  return sum / n;
}

void Trainer::Synchronize() {
  CUDA_CHECK(cudaStreamSynchronize(mlp_.Stream()));
}

Checkpoint Trainer::Result() {
  Checkpoint checkpoint;
  checkpoint.x_mean = x_mean_;
  checkpoint.x_scale = x_scale_;
  checkpoint.params = mlp_.Params();
  return checkpoint;
}

}  // namespace lab4
