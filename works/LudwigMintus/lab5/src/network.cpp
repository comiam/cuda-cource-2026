#include "network.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>

#include "layer.h"
#include "ops.h"
#include "training_graph.h"

namespace {

constexpr int norm_layer = 5;
constexpr int gamma_offset = ParameterCount() - 2 * feature_count;
constexpr int max_activation_size = 16 * 32 * 32;
constexpr unsigned random_seed = 42;

class Batch {
 public:
  explicit Batch(int capacity)
      : pixels(capacity * image_elements), labels(capacity) {}

  void Gather(const std::vector<Record>& data, const int* order, int offset,
              int n) {
    for (int i = 0; i < n; ++i) {
      const auto& item = data[order ? order[offset + i] : offset + i];
      std::copy_n(item.pixels, image_elements,
                  pixels.data() + i * image_elements);
      labels[i] = item.fine;
    }
  }

  std::vector<unsigned char> pixels;
  std::vector<int> labels;
};

class Model {
 public:
  Model(int capacity, const std::vector<float>& initial, bool training)
      : training_(training),
        raw_(Device<unsigned char>(capacity * image_elements)),
        input_(Device<float>(capacity * image_elements)),
        norm_(Device<float>(capacity * feature_count)),
        norm_stats_(Device<float>(2 * capacity)),
        loss_(Device<float>(capacity)),
        stats_(Device<float>(2)),
        weights_(Device<float>(ParameterCount())),
        gradient_(Device<float>(training ? ParameterCount() : 1)),
        first_(Device<float>(training ? ParameterCount() : 1)),
        second_(Device<float>(training ? ParameterCount() : 1)),
        g0_(Device<float>(training ? capacity * max_activation_size : 1)),
        g1_(Device<float>(training ? capacity * max_activation_size : 1)) {
#if TRAINING_GRAPHS
    Dnn(cudnnSetStream(handle_.get(), cudaStreamPerThread));
#endif
    int offset = 0;
    for (std::size_t i = 0; i < layer_specs.size(); ++i) {
      layers_[i] = std::make_unique<Layer>(layer_specs[i], capacity, training);
      offsets_[i] = offset;
      offset += layers_[i]->Parameters();
    }
    Upload(weights_.get(), initial.data(), initial.size());
    if (training_) {
      Cuda(cudaMemset(first_.get(), 0, ParameterCount() * sizeof(float)));
      Cuda(cudaMemset(second_.get(), 0, ParameterCount() * sizeof(float)));
    }
    SetBatch(capacity);
    ResetStats();
  }

  void Prepare(const Batch& batch, int n) {
    SetBatch(n);
    Upload(raw_.get(), batch.pixels.data(), n * image_elements);
  }

  void Forward(const int* labels, int* predictions) {
    const int n = batch_;
    Normalize(raw_.get(), input_.get(), n * image_elements);
    const float* current = input_.get();
    for (std::size_t i = 0; i < layers_.size(); ++i) {
      current = layers_[i]->Forward(handle_.get(), current,
                                    weights_.get() + offsets_[i],
                                    workspace_.get(), workspace_size_);
      if (i == norm_layer) {
        norm_input_ = current;
        LayerNorm(current, weights_.get() + gamma_offset,
                  weights_.get() + gamma_offset + feature_count, norm_.get(),
                  norm_stats_.get(), n);
        BiasRelu(norm_.get(), nullptr, n * feature_count, feature_count, 1,
                 true);
        current = norm_.get();
      }
    }
    logits_ = current;
    CrossEntropy(current, labels, loss_.get(), predictions,
                 training_ ? g0_.get() : nullptr, n);
    AccumulateStats(loss_.get(), predictions, labels, stats_.get(), n);
  }

  void Backward() {
    float* current = g0_.get();
    float* next = g1_.get();
    for (int i = static_cast<int>(layers_.size()) - 1; i >= 0; --i) {
      if (i == norm_layer) {
        ReluGradient(norm_.get(), current, batch_ * feature_count);
        LayerNormGrad(norm_input_, weights_.get() + gamma_offset, current,
                      norm_stats_.get(), next, gradient_.get() + gamma_offset,
                      gradient_.get() + gamma_offset + feature_count, batch_);
        std::swap(current, next);
      }
      layers_[i]->Backward(handle_.get(), weights_.get() + offsets_[i],
                           gradient_.get() + offsets_[i], current,
                           i > 0 ? next : nullptr, workspace_.get(),
                           workspace_size_);
      std::swap(current, next);
    }
  }

  void Update(float lr) {
    beta1_ *= 0.9f;
    beta2_ *= 0.999f;
    Adam(weights_.get(), gradient_.get(), first_.get(), second_.get(),
         ParameterCount(), lr, 1.0f - beta1_, 1.0f - beta2_);
  }

  void ResetStats() { Cuda(cudaMemset(stats_.get(), 0, 2 * sizeof(float))); }

  std::array<float, 2> Stats() const {
    std::array<float, 2> values;
    Download(values.data(), stats_.get(), values.size());
    if (!std::isfinite(values[0])) {
      throw std::runtime_error("Nonfinite loss");
    }
    return values;
  }

  std::vector<float> Weights() const {
    return ToHost(weights_.get(), ParameterCount());
  }
  std::vector<float> Gradient() const {
    return ToHost(gradient_.get(), ParameterCount());
  }
  std::vector<float> Logits() const {
    return ToHost(logits_, batch_ * class_count);
  }
  std::vector<float> Normalized() const {
    return ToHost(norm_.get(), batch_ * feature_count);
  }

 private:
  void SetBatch(int n) {
    if (batch_ == n) {
      return;
    }
    std::size_t needed = 0;
    for (auto& layer : layers_) {
      layer->SetBatch(n);
      needed = std::max(needed, layer->Workspace(handle_.get(), training_));
    }
    if (needed > workspace_size_) {
      workspace_ = Device<unsigned char>(needed);
      workspace_size_ = needed;
    }
    batch_ = n;
  }

  static std::vector<float> ToHost(const float* pointer, int count) {
    std::vector<float> result(count);
    Download(result.data(), pointer, result.size());
    return result;
  }

  bool training_;
  decltype(Device<unsigned char>(1)) raw_;
  decltype(Device<float>(1)) input_, norm_, norm_stats_, loss_, stats_,
      weights_, gradient_;
  decltype(Device<float>(1)) first_, second_, g0_, g1_;
  decltype(Device<unsigned char>(1)) workspace_{nullptr, cudaFree};
  std::size_t workspace_size_ = 0;
  decltype(MakeHandle<cudnnHandle_t>(cudnnCreate, cudnnDestroy)) handle_ =
      MakeHandle<cudnnHandle_t>(cudnnCreate, cudnnDestroy);
  std::array<std::unique_ptr<Layer>, layer_specs.size()> layers_;
  std::array<int, layer_specs.size()> offsets_{};
  const float* norm_input_ = nullptr;
  const float* logits_ = nullptr;
  int batch_ = 0;
  float beta1_ = 1;
  float beta2_ = 1;
};

int Epochs(int count, int batch, int requested) {
  if (requested > 0) {
    return requested;
  }
  const int steps = (count - 1) / batch + 1;
  return count <= 4096 ? std::clamp(1600 / steps, 16, 90) : 20;
}

}  // namespace

std::vector<float> InitialWeights() {
  std::vector<float> weights(ParameterCount());
  std::mt19937 rng(random_seed);
  int offset = 0;
  for (const Spec layer : layer_specs) {
    const float fan_in = layer.channels * layer.kernel * layer.kernel;
    std::normal_distribution<float> normal(0, std::sqrt(2.0f / fan_in));
    for (int i = 0; i < layer.WeightCount(); ++i) {
      weights[offset + i] = normal(rng);
    }
    offset += layer.WeightCount() + layer.filters;
  }
  std::fill_n(weights.data() + gamma_offset, feature_count, 1.0f);
  return weights;
}

std::vector<float> Train(const std::vector<Record>& data, Settings settings) {
  const int count = static_cast<int>(data.size());
  const int batch_size = std::min(settings.batch, count);
  const int epochs = Epochs(count, batch_size, settings.epochs);
  Model model(batch_size, InitialWeights(), true);
  Batch batch(batch_size);
  auto predictions = Device<int>(batch_size);
  auto labels = Device<int>(batch_size);
  std::vector<int> order(count);
  std::iota(order.begin(), order.end(), 0);
  std::mt19937 rng(random_seed);
  // Полный и последний неполный батчи используют разные размеры тензоров.
  TrainingGraph graphs[2];
  using Clock = std::chrono::steady_clock;
  Cuda(cudaStreamSynchronize(nullptr));
  const auto start = Clock::now();
  for (int epoch = 0; epoch < epochs; ++epoch) {
    std::shuffle(order.begin(), order.end(), rng);
    model.ResetStats();
    const float lr = epoch < epochs / 2
                         ? 0.002f
                         : (epoch < 4LL * epochs / 5 ? 0.001f : 0.0004f);
    for (int offset = 0; offset < count;) {
      const int n = std::min(batch_size, count - offset);
      batch.Gather(data, order.data(), offset, n);
      Upload(labels.get(), batch.labels.data(), n);
      model.Prepare(batch, n);
      graphs[n != batch_size].Run(epoch, [&] {
        model.Forward(labels.get(), predictions.get());
        model.Backward();
      });
      // CPU пересчитывает поправки Adam после каждого батча.
      model.Update(lr);
      offset += n;
    }
    const auto stats = model.Stats();
    std::cout << "epoch=" << epoch + 1 << " train_loss=" << stats[0] / count
              << " train_accuracy=" << stats[1] / count << '\n';
  }
  std::cout
      << "training_ms="
      << std::chrono::duration<double, std::milli>(Clock::now() - start).count()
      << '\n';
#if TRAINING_GRAPHS
  std::cout << "graph_launches=" << graphs[0].Launches() + graphs[1].Launches()
            << '\n';
#endif
  return model.Weights();
}

Evaluation Evaluate(const std::vector<Record>& data,
                    const std::vector<float>& weights, int batch_size) {
  const int count = static_cast<int>(data.size());
  batch_size = std::min(batch_size, count);
  Model model(batch_size, weights, false);
  Batch batch(batch_size);
  auto predictions = Device<int>(count);
  auto labels = Device<int>(count);
  for (int offset = 0; offset < count;) {
    const int n = std::min(batch_size, count - offset);
    batch.Gather(data, nullptr, offset, n);
    Upload(labels.get() + offset, batch.labels.data(), n);
    model.Prepare(batch, n);
    model.Forward(labels.get() + offset, predictions.get() + offset);
    offset += n;
  }
  auto mask = Device<int>(count);
  MarkErrors(predictions.get(), labels.get(), mask.get(), count);
  Evaluation result{std::vector<int>(count), Compact(mask.get(), count),
                    model.Stats()[0] / count};
  Download(result.predictions.data(), predictions.get(),
           result.predictions.size());
  return result;
}

StepResult InspectStep(const std::vector<Record>& data,
                       const std::vector<float>& weights) {
  const int n = static_cast<int>(data.size());
  Model model(n, weights, true);
  Batch batch(n);
  batch.Gather(data, nullptr, 0, n);
  auto labels = Device<int>(n);
  auto prediction = Device<int>(n);
  Upload(labels.get(), batch.labels.data(), n);
  model.Prepare(batch, n);
  model.Forward(labels.get(), prediction.get());
  model.Backward();
  return {model.Logits(), model.Normalized(), model.Gradient(),
          model.Stats()[0] / n};
}
