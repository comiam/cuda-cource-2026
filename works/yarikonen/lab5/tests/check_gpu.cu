#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <numeric>
#include <random>

#include "network.h"
#include "ops.h"

namespace {
void CheckScan() {
  std::mt19937 gen(42);
  for (int n : {0, 1, 71, 256, 257, 10000, 100003}) {
    for (int mode = 0; mode < 3; ++mode) {
      std::vector<int> mask(n), indices(n), expected;
      for (int i = 0; i < n; ++i) {
        mask[i] = mode == 2 ? gen() % 2 : mode;
      }
      std::iota(indices.begin(), indices.end(), 0);
      std::copy_if(indices.begin(), indices.end(), std::back_inserter(expected),
                   [&](int i) { return mask[i] != 0; });
      float us;
      auto result = Compact(mask, 100, us);
      if (result != expected) {
        throw std::runtime_error("Scan mismatch");
      }
      if (mode == 2) {
        std::printf("scan %d: %.3f us\n", n, us);
      }
    }
  }
}

void Upload(float *d_ptr, const std::vector<float> &values) {
  Check(cudaMemcpy(d_ptr, values.data(), values.size() * sizeof(float),
                   cudaMemcpyHostToDevice));
}
void Dump(std::ofstream &out, const float *d_ptr, int size) {
  std::vector<float> host(size);
  Check(cudaMemcpy(host.data(), d_ptr, size * sizeof(float),
                   cudaMemcpyDeviceToHost));
  out.write(reinterpret_cast<char *>(host.data()), size * sizeof(float));
}

void Step(std::ofstream &out, Net &net, bool cpu) {
  constexpr int n = 7;
  std::mt19937 gen(99);
  std::vector<unsigned char> bytes(n * pixels);
  std::vector<float> values(n * pixels);
  for (int i = 0; i < n * pixels; ++i) {
    bytes[i] = gen() % 256;
    values[i] = (bytes[i] - 127.5f) / 127.5f;
  }
  if (cpu) {
    Upload(net.d_x.data, values);
  } else {
    auto input = reinterpret_cast<unsigned char *>(net.d_temp.data);
    Check(
        cudaMemcpy(input, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
    Unpack(input, net.d_x.data, n);
  }
  Upload(net.d_y.data, {1, 22, 44, 55, 66, 77, 99});
  net.Forward(n);
  net.Loss(n);
  net.Backward(n);
  Dump(out, net.d_weights.data, net.count);
  Dump(out, net.d_x.data, n * pixels);
  Dump(out, net.layers[4].d_out.data, n * flat);
  Dump(out, net.d_norm.data, n * features);
  Dump(out, net.d_logits.data, n * classes);
  Dump(out, net.d_loss.data, n);
  Dump(out, net.d_grad_logits.data, n * classes);
  Dump(out, net.d_grads.data, net.count);
}

void TestOps(std::ofstream &out, Net &net) {
  int n = 3;
  float *x = net.d_x.data;
  float *g = net.d_weights.data + net.gamma;
  float *b = net.d_weights.data + net.beta;
  float *grad = net.d_grad_hidden.data;
  float *dg = net.d_grads.data + net.gamma;
  float *db = net.d_grads.data + net.beta;
  std::vector<float> host(n * features);
  std::vector<float> slope(features), bias(features), dy(n * features);
  for (int i = 0; i < n * features; ++i) {
    host[i] = sinf(i * 0.1f);
    dy[i] = 0.1f * cosf(i * 0.7f);
  }
  for (int j = 0; j < features; ++j) {
    slope[j] = 0.4f + 0.001f * j;
    bias[j] = 2.0f;
  }
  Upload(x, host);
  Upload(g, slope);
  Upload(b, bias);
  Upload(grad, dy);
  Normalize(x, g, b, net.d_norm.data, net.d_inv.data, net.d_hidden.data, n);
  NormGrad(grad, net.d_norm.data, net.d_inv.data, g, net.d_grad_linear.data, dg,
           db, n);
  Dump(out, x, n * features);
  Dump(out, grad, n * features);
  Dump(out, g, features);
  Dump(out, b, features);
  Dump(out, net.d_hidden.data, n * features);
  Dump(out, net.d_grad_linear.data, n * features);
  Dump(out, dg, features);
  Dump(out, db, features);
  host[0] = 1000;
  host[1] = -1000;
  Upload(x, host);
  Upload(net.d_y.data, {1, 30, 99});
  Classify(x, net.d_y.data, net.d_loss.data, net.d_pred.data,
           net.d_grad_logits.data, n);
  Dump(out, x, n * classes);
  Dump(out, net.d_loss.data, n);
  Dump(out, net.d_grad_logits.data, n * classes);
}
}  // namespace

int main() {
  CheckScan();
  Net net;
  net.Init(7, 42);
  std::ofstream out("build/step.bin", std::ios::binary);
  Step(out, net, true);
  Step(out, net, false);
  TestOps(out, net);
  out.close();
  return out ? 0 : 1;
}
