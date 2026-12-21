#include <algorithm>
#include <chrono>
#include <iostream>
#include <numeric>
#include <random>

#include "app.h"
#include "model.h"
#include "operations.h"

namespace {

struct Dataset {
  DeviceMemory d_x, d_y;
  std::vector<int> h_order;
  std::vector<float> h_x, h_y;
  Dataset(int n) : d_x(n), d_y(n), h_order(n), h_x(n), h_y(n) {
    std::iota(h_order.begin(), h_order.end(), 0);
  }

  void Shuffle(const Data &data, std::mt19937 &gen) {
    std::shuffle(h_order.begin(), h_order.end(), gen);
    for (size_t i = 0; i < h_order.size(); ++i) {
      h_x[i] = data.h_x[h_order[i]];
      h_y[i] = data.h_y[h_order[i]];
    }
    size_t bytes = h_order.size() * sizeof(float);
    CudaCheck(cudaMemcpy(d_x.data, h_x.data(), bytes, cudaMemcpyHostToDevice),
              "copy x");
    CudaCheck(cudaMemcpy(d_y.data, h_y.data(), bytes, cudaMemcpyHostToDevice),
              "copy y");
  }
};

double Epoch(const Options &o, const Dataset &data, Parameters &p,
             const TanhLayer &layer, Buffers &buf, Parameters &grad,
             float *d_loss, std::vector<float> &h_loss) {
  int size = static_cast<int>(data.h_order.size());
  for (int start = 0; start < size; start += o.batch) {
    int n = std::min(o.batch, size - start);
    int index = start / o.batch;
    const float *d_batch_x = data.d_x.data + start;
    Forward(p, layer, buf, d_batch_x, n);
    ComputeMse(buf.d_prediction.data, data.d_y.data + start, buf.d_errors.data,
               buf.d_grad_y.data, buf.d_partial.data, d_loss + index, n);
    Backward(p, layer, buf, d_batch_x, grad, n);
    Update(p, grad, o.lr);
    if (o.sync_loss) {
      CudaCheck(cudaMemcpy(&h_loss[index], d_loss + index, sizeof(float),
                           cudaMemcpyDeviceToHost),
                "read batch loss");
    }
  }
  if (!o.sync_loss) {
    CudaCheck(cudaMemcpy(h_loss.data(), d_loss, h_loss.size() * sizeof(float),
                         cudaMemcpyDeviceToHost),
              "read epoch losses");
  }
  double total = 0;
  for (int i = 0; i < size; i += o.batch) {
    total += h_loss[i / o.batch] * std::min(o.batch, size - i);
  }
  return total / size;
}

}  // namespace

void Train(const Options &o, const Data &data, Parameters &p,
           const TanhLayer &layer) {
  int size = static_cast<int>(data.h_x.size());
  int batches = 1 + (size - 1) / o.batch;
  Dataset dataset(size);
  Buffers buf(std::min(size, o.batch));
  Parameters grad;
  DeviceMemory d_loss(batches);
  std::vector<float> h_loss(batches);
  std::mt19937 gen(o.seed);
  InitParameters(p, o.seed);
  int warmup = std::min(10, o.epochs - 1);
  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();
  double mse = 0;
  for (int epoch = 0; epoch < o.epochs; ++epoch) {
    if (epoch == warmup) {
      start = Clock::now();
    }
    dataset.Shuffle(data, gen);
    mse = Epoch(o, dataset, p, layer, buf, grad, d_loss.data, h_loss);
  }
  double us =
      std::chrono::duration<double, std::micro>(Clock::now() - start).count();
  std::cout << "updates=" << 1LL * batches * o.epochs << " online_mse=" << mse
            << " us_per_step=" << us / (o.epochs - warmup) / batches << '\n';
}

std::vector<float> Predict(const Data &data, const Parameters &p,
                           const TanhLayer &layer) {
  int size = static_cast<int>(data.h_x.size());
  int capacity = std::min(4096, size);
  Buffers buf(capacity);
  DeviceMemory d_x(capacity);
  std::vector<float> h_prediction(size);
  for (int i = 0; i < size; i += capacity) {
    int n = std::min(capacity, size - i);
    CudaCheck(cudaMemcpy(d_x.data, data.h_x.data() + i, n * sizeof(float),
                         cudaMemcpyHostToDevice),
              "eval input");
    Forward(p, layer, buf, d_x.data, n);
    CudaCheck(cudaMemcpy(h_prediction.data() + i, buf.d_prediction.data,
                         n * sizeof(float), cudaMemcpyDeviceToHost),
              "eval output");
  }
  return h_prediction;
}
