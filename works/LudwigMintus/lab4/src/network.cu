#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>

#include "device.h"
#include "network.h"
#include "training_graph.h"

#ifndef LAB4_RESIDENT
#define LAB4_RESIDENT 1
#endif

namespace {

constexpr int block_size = 256;
constexpr int parameter_count = 3 * hidden_size + 1;
constexpr unsigned random_seed = 42;
constexpr float one = 1.0f;
constexpr float zero = 0.0f;

__global__ void HiddenAffine(const Point* points, const float* w, int n,
                             float* hidden) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n * hidden_size) {
    const int h = i % hidden_size;
    hidden[i] =
        w[h] * (points[i / hidden_size].x * input_scale) + w[hidden_size + h];
  }
}

__global__ void OutputAffine(const float* hidden, const float* w, int n,
                             float* prediction) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float sum = w[3 * hidden_size];
    for (int h = 0; h < hidden_size; ++h) {
      sum += w[2 * hidden_size + h] * hidden[i * hidden_size + h];
    }
    prediction[i] = sum;
  }
}

__global__ void LossMap(const Point* points, const float* prediction, int n,
                        float* squares, float* dy) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float error = prediction[i] - points[i].y;
    squares[i] = error * error;
    dy[i] = 2.0f * error / n;
  }
}

__global__ void HiddenGradient(const float* dy, const float* w, int n,
                               float* gradient) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n * hidden_size) {
    gradient[i] = dy[i / hidden_size] * w[2 * hidden_size + i % hidden_size];
  }
}

__global__ void ParameterGradient(const Point* points, const float* hidden,
                                  const float* dz, const float* dy, int n,
                                  float* gradient) {
  const int p = threadIdx.x;
  const int h = p % hidden_size;
  float sum = 0;
  for (int i = 0; i < n; ++i) {
    if (p < hidden_size) {
      sum += dz[i * hidden_size + h] * (points[i].x * input_scale);
    } else if (p < 2 * hidden_size) {
      sum += dz[i * hidden_size + h];
    } else if (p < 3 * hidden_size) {
      sum += dy[i] * hidden[i * hidden_size + h];
    } else {
      sum += dy[i];
    }
  }
  gradient[p] = sum;
}

__global__ void Update(float* w, const float* gradient, float lr) {
  const int i = threadIdx.x;
  w[i] -= lr * gradient[i];
}

__global__ void ReduceBlocks(const float* values, int n, float* sums) {
  __shared__ float tile[block_size];
  const int lane = threadIdx.x;
  const int i = blockIdx.x * block_size + lane;
  tile[lane] = i < n ? values[i] : 0.0f;
  __syncthreads();
  for (int stride = block_size / 2; stride > 0; stride /= 2) {
    if (lane < stride) {
      tile[lane] += tile[lane + stride];
    }
    __syncthreads();
  }
  if (lane == 0) {
    sums[blockIdx.x] = tile[0];
  }
}

int Blocks(int count) { return (count - 1) / block_size + 1; }

class Reduce {
 public:
  explicit Reduce(int capacity)
      : a_(Device<float>(Blocks(capacity))),
        b_(Device<float>(Blocks(capacity))) {}

  void Sum(const float* input, int count, float* result) const {
    float* next = a_.get();
    while (count > block_size) {
      const int blocks = Blocks(count);
      ReduceBlocks<<<blocks, block_size>>>(input, count, next);
      Cuda(cudaGetLastError());
      input = next;
      next = next == a_.get() ? b_.get() : a_.get();
      count = blocks;
    }
    ReduceBlocks<<<1, block_size>>>(input, count, result);
    Cuda(cudaGetLastError());
  }

 private:
  decltype(Device<float>(0)) a_, b_;
};

class Network {
 public:
  Network(int batch, const Weights& initial)
      : z_(Device<float>(batch * hidden_size)),
        h_(Device<float>(batch * hidden_size)),
        dh_(Device<float>(batch * hidden_size)),
        dz_(Device<float>(batch * hidden_size)),
        y_(Device<float>(batch)),
        dy_(Device<float>(batch)),
        square_(Device<float>(batch)),
        weights_(Device<float>(parameter_count)),
        grad_(Device<float>(parameter_count)),
        reduce_(batch) {
#if TRAINING_GRAPHS
    Dnn(cudnnSetStream(handle_.get(), cudaStreamPerThread));
#endif
    Upload(weights_.get(), initial.data(), initial.size());
    Dnn(cudnnSetActivationDescriptor(tanh_.get(), CUDNN_ACTIVATION_TANH,
                                     CUDNN_PROPAGATE_NAN, 0));
  }

  void Forward(const Point* input, int n) {
    if (n != batch_) {
      Dnn(cudnnSetTensor4dDescriptor(tensor_.get(), CUDNN_TENSOR_NCHW,
                                     CUDNN_DATA_FLOAT, n, hidden_size, 1, 1));
      batch_ = n;
    }
    HiddenAffine<<<Blocks(n * hidden_size), block_size>>>(input, weights_.get(),
                                                          n, z_.get());
    Cuda(cudaGetLastError());
    Dnn(cudnnActivationForward(handle_.get(), tanh_.get(), &one, tensor_.get(),
                               z_.get(), &zero, tensor_.get(), h_.get()));
    OutputAffine<<<Blocks(n), block_size>>>(h_.get(), weights_.get(), n,
                                            y_.get());
    Cuda(cudaGetLastError());
  }

  void Backward(const Point* input, int n, float* sum) {
    LossMap<<<Blocks(n), block_size>>>(input, y_.get(), n, square_.get(),
                                       dy_.get());
    Cuda(cudaGetLastError());
    reduce_.Sum(square_.get(), n, sum);
    HiddenGradient<<<Blocks(n * hidden_size), block_size>>>(
        dy_.get(), weights_.get(), n, dh_.get());
    Cuda(cudaGetLastError());
    Dnn(cudnnActivationBackward(handle_.get(), tanh_.get(), &one, tensor_.get(),
                                h_.get(), tensor_.get(), dh_.get(),
                                tensor_.get(), z_.get(), &zero, tensor_.get(),
                                dz_.get()));
    ParameterGradient<<<1, parameter_count>>>(input, h_.get(), dz_.get(),
                                              dy_.get(), n, grad_.get());
    Cuda(cudaGetLastError());
  }

  void Sgd(float lr) {
    Update<<<1, parameter_count>>>(weights_.get(), grad_.get(), lr);
    Cuda(cudaGetLastError());
  }

  void TrainEpoch(const std::vector<Point>& points, Point* input, int batch,
                  float* squares, float lr) {
    const int count = static_cast<int>(points.size());
    int step = 0;
    for (int offset = 0; offset < count; ++step) {
      const int n = std::min(batch, count - offset);
      if (!LAB4_RESIDENT) {
        Upload(input, points.data() + offset, n);
      }
      const Point* x = input + (LAB4_RESIDENT ? offset : 0);
      Forward(x, n);
      Backward(x, n, squares + step);
      Sgd(lr);
      offset += n;
    }
  }

  void ReadPredictions(float* out, int n) const { Download(out, y_.get(), n); }
  Weights ReadWeights() const {
    Weights result;
    Download(result.data(), weights_.get(), result.size());
    return result;
  }
  Weights ReadGradient() const {
    Weights result;
    Download(result.data(), grad_.get(), result.size());
    return result;
  }

 private:
  decltype(Device<float>(0)) z_, h_, dh_, dz_, y_, dy_, square_, weights_,
      grad_;
  Reduce reduce_;
  decltype(MakeHandle<cudnnHandle_t>(cudnnCreate, cudnnDestroy)) handle_ =
      MakeHandle<cudnnHandle_t>(cudnnCreate, cudnnDestroy);
  decltype(MakeHandle<cudnnTensorDescriptor_t>(
      cudnnCreateTensorDescriptor, cudnnDestroyTensorDescriptor)) tensor_ =
      MakeHandle<cudnnTensorDescriptor_t>(cudnnCreateTensorDescriptor,
                                          cudnnDestroyTensorDescriptor);
  decltype(MakeHandle<cudnnActivationDescriptor_t>(
      cudnnCreateActivationDescriptor,
      cudnnDestroyActivationDescriptor)) tanh_ =
      MakeHandle<cudnnActivationDescriptor_t>(cudnnCreateActivationDescriptor,
                                              cudnnDestroyActivationDescriptor);
  int batch_ = 0;
};

}  // namespace

Weights InitialWeights() {
  std::mt19937 rng(random_seed);
  std::uniform_real_distribution<float> hidden(-2.0f, 2.0f);
  std::uniform_real_distribution<float> output(-0.2f, 0.2f);
  Weights weights{};
  for (int h = 0; h < hidden_size; ++h) {
    weights[h] = hidden(rng);
    weights[hidden_size + h] = hidden(rng) * 0.5f;
    weights[2 * hidden_size + h] = output(rng);
  }
  return weights;
}

Weights Train(std::vector<Point> points, Settings settings) {
  const int count = static_cast<int>(points.size());
  const int batch = std::min(settings.batch, count);
  const int batches = (count - 1) / batch + 1;
  Network model(batch, InitialWeights());
  auto input = Device<Point>(LAB4_RESIDENT ? count : batch);
  auto squares = Device<float>(batches);
  std::vector<float> loss(batches);
  std::mt19937 rng(random_seed);
  // Ядро SGD получает lr по значению. У каждой фазы свой граф.
  TrainingGraph graphs[2];
  using Clock = std::chrono::steady_clock;
  Cuda(cudaStreamSynchronize(nullptr));
  const auto start = Clock::now();
  for (int epoch = 0; epoch < settings.epochs; ++epoch) {
    std::shuffle(points.begin(), points.end(), rng);
    if (LAB4_RESIDENT) {
      Upload(input.get(), points.data(), count);
    }
    const bool late = epoch >= settings.epochs - settings.epochs / 4;
    graphs[late].Run(epoch, [&] {
      model.TrainEpoch(points, input.get(), batch, squares.get(),
                       late ? 0.04f : 0.08f);
    });
    if (epoch == 0 || (epoch + 1) % 100 == 0 || epoch + 1 == settings.epochs) {
      Download(loss.data(), squares.get(), batches);
      const double mse = std::accumulate(loss.begin(), loss.end(), 0.0) / count;
      std::cout << "epoch=" << epoch + 1 << " train_mse=" << mse << '\n';
    }
  }
  std::cout
      << "updates=" << static_cast<long long>(settings.epochs) * batches
      << " training_ms="
      << std::chrono::duration<double, std::milli>(Clock::now() - start).count()
      << '\n';
#if TRAINING_GRAPHS
  std::cout << "graph_launches=" << graphs[0].Launches() + graphs[1].Launches()
            << '\n';
#endif
  return model.ReadWeights();
}

std::vector<float> Predict(const std::vector<Point>& points,
                           const Weights& weights, int batch) {
  const int count = static_cast<int>(points.size());
  batch = std::min(count, batch);
  Network model(batch, weights);
  auto x = Device<Point>(batch);
  std::vector<float> output(count);
  for (int offset = 0; offset < count;) {
    const int n = std::min(batch, count - offset);
    Upload(x.get(), points.data() + offset, n);
    model.Forward(x.get(), n);
    model.ReadPredictions(output.data() + offset, n);
    offset += n;
  }
  return output;
}

StepResult InspectStep(const std::vector<Point>& points, const Weights& weights,
                       float lr) {
  const int n = static_cast<int>(points.size());
  Network model(n, weights);
  auto x = Device<Point>(n);
  auto sum = Device<float>(1);
  Upload(x.get(), points.data(), points.size());
  model.Forward(x.get(), n);
  model.Backward(x.get(), n, sum.get());
  model.Sgd(lr);
  StepResult result{std::vector<float>(n), 0.0f, model.ReadGradient(),
                    model.ReadWeights()};
  model.ReadPredictions(result.predictions.data(), n);
  Download(&result.mse, sum.get(), 1);
  result.mse /= n;
  return result;
}

float CheckReduce(const std::vector<float>& values) {
  Reduce reduce(static_cast<int>(values.size()));
  auto input = Device<float>(values.size());
  auto sum = Device<float>(1);
  Upload(input.get(), values.data(), values.size());
  reduce.Sum(input.get(), static_cast<int>(values.size()), sum.get());
  float result;
  Download(&result, sum.get(), 1);
  return result;
}
