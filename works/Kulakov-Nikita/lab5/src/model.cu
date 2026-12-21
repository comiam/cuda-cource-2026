#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

#include "common.h"
#include "model.h"
#include "ops.h"

namespace lab5 {
namespace {
enum class Kind { conv, pool, dense, norm };
struct Shape {
  int c, h, w;
  int Size() const { return c * h * w; }
};
struct Handles {
  cudnnHandle_t dnn = nullptr;
  cublasHandle_t blas = nullptr;
  Handles() {
    CheckDnn(cudnnCreate(&dnn));
    try {
      CheckBlas(cublasCreate(&blas));
      CheckBlas(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH));
    } catch (...) {
      if (blas) cublasDestroy(blas);
      cudnnDestroy(dnn);
      throw;
    }
  }
  ~Handles() {
    cublasDestroy(blas);
    cudnnDestroy(dnn);
  }
};
struct Descriptors {
  cudnnTensorDescriptor_t x = nullptr, y = nullptr;
  cudnnFilterDescriptor_t filter = nullptr;
  cudnnConvolutionDescriptor_t conv = nullptr;
  cudnnPoolingDescriptor_t pool = nullptr;
  ~Descriptors() {
    if (x) cudnnDestroyTensorDescriptor(x);
    if (y) cudnnDestroyTensorDescriptor(y);
    if (filter) cudnnDestroyFilterDescriptor(filter);
    if (conv) cudnnDestroyConvolutionDescriptor(conv);
    if (pool) cudnnDestroyPoolingDescriptor(pool);
  }
};
struct Param {
  Buffer<float> value, grad, velocity;
  explicit Param(int size) : value(size), grad(size), velocity(size) {
    if (size) {
      grad.Zero();
      velocity.Zero();
    }
  }
};
struct Layer {
  Kind kind;
  Shape in, out;
  bool relu;
  Descriptors desc;
  Param weights, bias;
  Buffer<float> y, dx, mean, inv;
  const float* x = nullptr;
  int last_n = 0;
  Layer(Kind type, Shape input, Shape output, int kernel, int batch,
        bool activate, std::mt19937& rng)
      : kind(type),
        in(input),
        out(output),
        relu(activate),
        weights(type == Kind::conv    ? out.c * in.c * kernel * kernel
                : type == Kind::dense ? out.Size() * in.Size()
                : type == Kind::norm  ? in.Size()
                                      : 0),
        bias(type == Kind::pool ? 0 : out.c),
        y(batch * out.Size()),
        dx(batch * in.Size()),
        mean(type == Kind::norm ? batch : 0),
        inv(type == Kind::norm ? batch : 0) {
    if (weights.value.size()) {
      int fan = type == Kind::conv ? in.c * kernel * kernel : in.Size();
      std::normal_distribution<float> distribution(0, std::sqrt(2.0f / fan));
      std::vector<float> values(weights.value.size());
      for (float& v : values) v = type == Kind::norm ? 1.0f : distribution(rng);
      weights.value.Upload(values.data(), values.size());
      bias.value.Zero();
    }
    if (type == Kind::conv || type == Kind::pool) {
      CheckDnn(cudnnCreateTensorDescriptor(&desc.x));
      CheckDnn(cudnnCreateTensorDescriptor(&desc.y));
    }
    if (type == Kind::conv) {
      CheckDnn(cudnnCreateFilterDescriptor(&desc.filter));
      CheckDnn(cudnnSetFilter4dDescriptor(desc.filter, CUDNN_DATA_FLOAT,
                                          CUDNN_TENSOR_NCHW, out.c, in.c,
                                          kernel, kernel));
      CheckDnn(cudnnCreateConvolutionDescriptor(&desc.conv));
      CheckDnn(cudnnSetConvolution2dDescriptor(
          desc.conv, kernel / 2, kernel / 2, 1, 1, 1, 1,
          CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
      CheckDnn(cudnnSetConvolutionMathType(desc.conv, CUDNN_FMA_MATH));
    }
    if (type == Kind::pool) {
      CheckDnn(cudnnCreatePoolingDescriptor(&desc.pool));
      CheckDnn(cudnnSetPooling2dDescriptor(
          desc.pool, CUDNN_POOLING_MAX_DETERMINISTIC, CUDNN_PROPAGATE_NAN, 2, 2,
          0, 0, 2, 2));
    }
  }
  void SetBatch(int n) {
    if (last_n == n) return;
    last_n = n;
    if (desc.x) {
      CheckDnn(cudnnSetTensor4dDescriptor(
          desc.x, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, n, in.c, in.h, in.w));
      CheckDnn(cudnnSetTensor4dDescriptor(
          desc.y, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, n, out.c, out.h, out.w));
    }
  }
  static void Reserve(Buffer<unsigned char>& work, size_t size) {
    if (size > work.size()) work = Buffer<unsigned char>(size);
  }
  void Forward(Handles& handles, Buffer<unsigned char>& work,
               const float* input, int n, bool fused) {
    x = input;
    SetBatch(n);
    float one = 1, zero = 0;
    if (kind == Kind::conv) {
      size_t bytes = 0;
      auto algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
      CheckDnn(cudnnGetConvolutionForwardWorkspaceSize(
          handles.dnn, desc.x, desc.filter, desc.conv, desc.y, algo, &bytes));
      Reserve(work, bytes);
      CheckDnn(cudnnConvolutionForward(
          handles.dnn, &one, desc.x, x, desc.filter, weights.value.data(),
          desc.conv, algo, work.data(), bytes, &zero, desc.y, y.data()));
      Affine(y.data(), bias.value.data(), n, out.c, out.h * out.w, relu, fused);
    } else if (kind == Kind::pool) {
      CheckDnn(cudnnPoolingForward(handles.dnn, desc.pool, &one, desc.x, x,
                                   &zero, desc.y, y.data()));
    } else if (kind == Kind::dense) {
      // Row-major W[out,in], X[n,in]; column-major view computes Y^T=W X^T.
      CheckBlas(cublasSgemm(handles.blas, CUBLAS_OP_T, CUBLAS_OP_N, out.c, n,
                            in.Size(), &one, weights.value.data(), in.Size(), x,
                            in.Size(), &zero, y.data(), out.c));
      Affine(y.data(), bias.value.data(), n, out.c, 1, relu, fused);
    } else {
      LayerNorm(x, weights.value.data(), bias.value.data(), y.data(),
                mean.data(), inv.data(), n, in.Size());
      if (relu) Relu(y.data(), n * out.Size());
    }
  }
  void Backward(Handles& handles, Buffer<unsigned char>& work, float* dy,
                int n) {
    float one = 1, zero = 0;
    if (relu) ReluBackward(dy, y.data(), n * out.Size());
    if (kind == Kind::conv) {
      size_t bytes = 0;
      auto filter_algo = CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0;
      auto data_algo = CUDNN_CONVOLUTION_BWD_DATA_ALGO_0;
      CheckDnn(cudnnGetConvolutionBackwardFilterWorkspaceSize(
          handles.dnn, desc.x, desc.y, desc.conv, desc.filter, filter_algo,
          &bytes));
      Reserve(work, bytes);
      CheckDnn(cudnnConvolutionBackwardFilter(
          handles.dnn, &one, desc.x, x, desc.y, dy, desc.conv, filter_algo,
          work.data(), bytes, &zero, desc.filter, weights.grad.data()));
      CheckDnn(cudnnGetConvolutionBackwardDataWorkspaceSize(
          handles.dnn, desc.filter, desc.y, desc.conv, desc.x, data_algo,
          &bytes));
      Reserve(work, bytes);
      CheckDnn(cudnnConvolutionBackwardData(
          handles.dnn, &one, desc.filter, weights.value.data(), desc.y, dy,
          desc.conv, data_algo, work.data(), bytes, &zero, desc.x, dx.data()));
      BiasGradient(dy, bias.grad.data(), n, out.c, out.h * out.w);
    } else if (kind == Kind::pool) {
      CheckDnn(cudnnPoolingBackward(handles.dnn, desc.pool, &one, desc.y,
                                    y.data(), desc.y, dy, desc.x, x, &zero,
                                    desc.x, dx.data()));
    } else if (kind == Kind::dense) {
      CheckBlas(cublasSgemm(handles.blas, CUBLAS_OP_N, CUBLAS_OP_T, in.Size(),
                            out.c, n, &one, x, in.Size(), dy, out.c, &zero,
                            weights.grad.data(), in.Size()));
      CheckBlas(cublasSgemm(handles.blas, CUBLAS_OP_N, CUBLAS_OP_N, in.Size(),
                            n, out.c, &one, weights.value.data(), in.Size(), dy,
                            out.c, &zero, dx.data(), in.Size()));
      BiasGradient(dy, bias.grad.data(), n, out.c, 1);
    } else {
      LayerNormBackward(x, weights.value.data(), mean.data(), inv.data(), dy,
                        dx.data(), weights.grad.data(), bias.grad.data(), n,
                        in.Size());
    }
  }
  void Step(float lr) {
    for (Param* p : {&weights, &bias}) {
      if (p->value.size())
        Update(p->value.data(), p->grad.data(), p->velocity.data(),
               static_cast<int>(p->value.size()), lr);
    }
  }
};
struct Events {
  cudaEvent_t a = nullptr, b = nullptr;
  explicit Events(bool active) {
    if (active) {
      CheckCuda(cudaEventCreate(&a));
      CheckCuda(cudaEventCreate(&b));
    }
  }
  ~Events() {
    if (a) cudaEventDestroy(a);
    if (b) cudaEventDestroy(b);
  }
  void Start() {
    if (a) CheckCuda(cudaEventRecord(a));
  }
  float End() {
    if (!a) return 0;
    CheckCuda(cudaEventRecord(b));
    CheckCuda(cudaEventSynchronize(b));
    float ms = 0;
    CheckCuda(cudaEventElapsedTime(&ms, a, b));
    return ms;
  }
};
}  // namespace

struct Model::Impl {
  Handles handles;
  int batch;
  bool fused;
  Buffer<float> input, probabilities, loss, grad;
  Buffer<int> labels, pred;
  Buffer<unsigned char> work;
  std::vector<std::unique_ptr<Layer>> layers;
  std::vector<float> host_loss;
  std::vector<int> host_pred;
  Impl(int capacity, unsigned seed, bool combine)
      : batch(capacity),
        fused(combine),
        input(capacity * 3072),
        probabilities(capacity * 100),
        loss(capacity),
        grad(capacity * 100),
        labels(capacity),
        pred(capacity),
        host_loss(capacity),
        host_pred(capacity) {
    std::mt19937 rng(seed);
    Shape shape{3, 32, 32};
    auto add = [&](Kind kind, Shape out, int kernel, bool relu) {
      layers.push_back(
          std::make_unique<Layer>(kind, shape, out, kernel, batch, relu, rng));
      shape = out;
    };
    add(Kind::conv, {16, 32, 32}, 3, true);
    add(Kind::pool, {16, 16, 16}, 2, false);
    add(Kind::conv, {32, 16, 16}, 5, true);
    add(Kind::pool, {32, 8, 8}, 2, false);
    add(Kind::conv, {48, 8, 8}, 3, true);
    add(Kind::conv, {48, 8, 8}, 3, true);
    add(Kind::conv, {32, 8, 8}, 3, true);
    add(Kind::pool, {32, 4, 4}, 2, false);
    add(Kind::dense, {128, 1, 1}, 0, false);
    add(Kind::norm, {128, 1, 1}, 0, true);
    add(Kind::dense, {64, 1, 1}, 0, true);
    add(Kind::dense, {100, 1, 1}, 0, false);
  }
  size_t Bytes() const {
    size_t bytes = work.size() +
                   sizeof(float) * (input.size() + probabilities.size() +
                                    loss.size() + grad.size()) +
                   sizeof(int) * (labels.size() + pred.size());
    for (const auto& l : layers) {
      bytes += sizeof(float) *
               (l->y.size() + l->dx.size() + l->mean.size() + l->inv.size() +
                3 * (l->weights.value.size() + l->bias.value.size()));
    }
    return bytes;
  }
};
Model::Model(int batch, unsigned seed, bool fused)
    : impl_(std::make_unique<Impl>(batch, seed, fused)) {}
Model::~Model() = default;
Metrics Model::Run(const float* x, const int* labels, int n, bool train,
                   float lr, std::vector<int>* predictions, Profile* profile) {
  auto& m = *impl_;
  if (n <= 0 || n > m.batch) throw std::invalid_argument("invalid batch");
  Events timer(profile != nullptr);
  timer.Start();
  m.input.Upload(x, n * 3072);
  m.labels.Upload(labels, n);
  if (profile) profile->ms[0] += timer.End();
  timer.Start();
  const float* current = m.input.data();
  for (auto& layer : m.layers) {
    layer->Forward(m.handles, m.work, current, n, m.fused);
    current = layer->y.data();
  }
  CrossEntropy(current, m.labels.data(), m.probabilities.data(), m.loss.data(),
               m.grad.data(), m.pred.data(), n);
  if (profile) profile->ms[1] += timer.End();
  if (train) {
    timer.Start();
    float* g = m.grad.data();
    for (auto it = m.layers.rbegin(); it != m.layers.rend(); ++it) {
      (*it)->Backward(m.handles, m.work, g, n);
      g = (*it)->dx.data();
    }
    if (profile) profile->ms[2] += timer.End();
    timer.Start();
    if (lr != 0)
      for (auto& layer : m.layers) layer->Step(lr);
    if (profile) profile->ms[3] += timer.End();
  }
  m.loss.Download(m.host_loss.data(), n);
  m.pred.Download(m.host_pred.data(), n);
  Metrics metrics;
  for (int i = 0; i < n; ++i) {
    metrics.loss += m.host_loss[i];
    metrics.correct += m.host_pred[i] == labels[i];
  }
  if (predictions)
    predictions->insert(predictions->end(), m.host_pred.begin(),
                        m.host_pred.begin() + n);
  if (profile)
    profile->peak_device_bytes =
        std::max(profile->peak_device_bytes, m.Bytes());
  return metrics;
}
size_t Model::ParameterCount() const {
  size_t count = 0;
  for (const auto& l : impl_->layers)
    count += l->weights.value.size() + l->bias.value.size();
  return count;
}
std::vector<float> Model::Weights() const {
  std::vector<float> result;
  for (const auto& l : impl_->layers) {
    for (const Param* p : {&l->weights, &l->bias}) {
      if (p->value.size()) {
        auto values = p->value.Host();
        result.insert(result.end(), values.begin(), values.end());
      }
    }
  }
  return result;
}
std::vector<float> Model::Gradients() const {
  std::vector<float> result;
  for (const auto& l : impl_->layers) {
    for (const Param* p : {&l->weights, &l->bias}) {
      if (p->grad.size()) {
        auto values = p->grad.Host();
        result.insert(result.end(), values.begin(), values.end());
      }
    }
  }
  return result;
}
std::vector<float> Model::Output(int layer, int n) const {
  auto& l = *impl_->layers.at(layer);
  std::vector<float> result(n * l.out.Size());
  l.y.Download(result.data(), result.size());
  return result;
}
void Model::SetWeights(const std::vector<float>& weights) {
  if (weights.size() != ParameterCount())
    throw std::invalid_argument("wrong weight count");
  size_t offset = 0;
  for (const auto& l : impl_->layers) {
    for (Param* p : {&l->weights, &l->bias}) {
      if (p->value.size()) {
        p->value.Upload(weights.data() + offset, p->value.size());
        p->velocity.Zero();
        offset += p->value.size();
      }
    }
  }
}
}  // namespace lab5
