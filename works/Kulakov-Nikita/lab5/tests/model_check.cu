#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "common.h"
#include "model.h"
#include "ops.h"

namespace {
void Write(std::ofstream& out, const std::vector<float>& v) {
  out.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(float));
}
void Compare(const std::vector<float>& a, const std::vector<float>& b,
             float tol) {
  if (a.size() != b.size()) throw std::runtime_error("size mismatch");
  float error = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
      throw std::runtime_error("nonfinite");
    error = std::max(error, std::abs(a[i] - b[i]));
  }
  std::cout << "fused comparison max_abs_error=" << error << '\n';
  if (error > tol) throw std::runtime_error("fused mismatch");
}
void Check(const char* path) {
  constexpr int n = 2;
  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> dist(-0.9f, 0.9f);
  std::vector<float> x(n * 3072);
  for (float& v : x) v = dist(rng);
  int labels[] = {1, 23};
  lab5::Model model(n, 2026, true), baseline(n, 2026, false);
  auto w = model.Weights();
  baseline.SetWeights(w);
  auto metrics = model.Run(x.data(), labels, n, true, 0);
  auto gradient = model.Gradients();
  baseline.Run(x.data(), labels, n, true, 0);
  Compare(model.Output(11, n), baseline.Output(11, n), 1e-5f);
  Compare(gradient, baseline.Gradients(), 3e-4f);
  std::ofstream out(path, std::ios::binary);
  Write(out, x);
  Write(out, w);
  Write(out, gradient);
  for (int layer : {1, 3, 7, 9, 11}) Write(out, model.Output(layer, n));
  Write(out, {static_cast<float>(metrics.loss / n)});
  model.Run(x.data(), labels, n, true, 0.025f);
  Write(out, model.Weights());
  if (!out) throw std::runtime_error("cannot write model output");
  // Central differences for the final bias and a high-gradient final weight.
  int count = static_cast<int>(w.size());
  auto first = gradient.begin() + count - 6500;
  auto last = gradient.begin() + count - 100;
  int selected = std::max_element(first, last,
                                  [](float a, float b) {
                                    return std::abs(a) < std::abs(b);
                                  }) -
                 gradient.begin();
  for (int index : {selected, count - 99}) {
    constexpr float eps = 1e-3f;
    auto changed = w;
    changed[index] += eps;
    model.SetWeights(changed);
    double plus = model.Run(x.data(), labels, n, false, 0).loss / n;
    changed[index] -= 2 * eps;
    model.SetWeights(changed);
    double minus = model.Run(x.data(), labels, n, false, 0).loss / n;
    double numeric = (plus - minus) / (2 * eps);
    double error = std::abs(numeric - gradient[index]);
    std::cout << "model finite difference index=" << index << " error=" << error
              << '\n';
    if (error > 2e-3) throw std::runtime_error("network gradient mismatch");
  }
}
void AffineBench() {
  constexpr int n = 32, c = 16, spatial = 1024, repeat = 200;
  lab5::Buffer<float> x(n * c * spatial), bias(c);
  x.Zero();
  bias.Zero();
  std::cout << "mode,mean_affine_ms\n";
  for (bool fused : {false, true}) {
    for (int i = 0; i < 10; ++i)
      lab5::Affine(x.data(), bias.data(), n, c, spatial, true, fused);
    cudaEvent_t start, stop;
    lab5::CheckCuda(cudaEventCreate(&start));
    lab5::CheckCuda(cudaEventCreate(&stop));
    lab5::CheckCuda(cudaEventRecord(start));
    for (int i = 0; i < repeat; ++i)
      lab5::Affine(x.data(), bias.data(), n, c, spatial, true, fused);
    lab5::CheckCuda(cudaEventRecord(stop));
    lab5::CheckCuda(cudaEventSynchronize(stop));
    float ms = 0;
    lab5::CheckCuda(cudaEventElapsedTime(&ms, start, stop));
    lab5::CheckCuda(cudaEventDestroy(start));
    lab5::CheckCuda(cudaEventDestroy(stop));
    std::cout << (fused ? "fused" : "separate") << ',' << ms / repeat << '\n';
  }
}
void Bench() {
  constexpr int n = 32, steps = 30;
  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> dist(-1, 1);
  std::vector<float> x(n * 3072);
  std::vector<int> labels(n);
  for (float& v : x) v = dist(rng);
  for (int& v : labels) v = rng() % 100;
  std::cout
      << "mode,median_step_ms,transfer_ms,forward_ms,backward_ms,update_ms,"
         "buffers_bytes,process_delta_bytes\n";
  for (bool fused : {false, true}) {
    size_t free_before = 0, total = 0, free_after = 0;
    lab5::CheckCuda(cudaMemGetInfo(&free_before, &total));
    lab5::Model model(n, 2026, fused);
    for (int i = 0; i < 5; ++i)
      model.Run(x.data(), labels.data(), n, true, 0.001f);
    std::vector<double> samples;
    for (int i = 0; i < steps; ++i) {
      auto start = std::chrono::steady_clock::now();
      model.Run(x.data(), labels.data(), n, true, 0.001f);
      samples.push_back(std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - start)
                            .count());
    }
    std::sort(samples.begin(), samples.end());
    lab5::Profile profile;
    for (int i = 0; i < steps; ++i)
      model.Run(x.data(), labels.data(), n, true, 0.001f, nullptr, &profile);
    lab5::CheckCuda(cudaMemGetInfo(&free_after, &total));
    std::cout << (fused ? "fused" : "separate") << ','
              << (samples[steps / 2] + samples[steps / 2 - 1]) / 2;
    for (double ms : profile.ms) std::cout << ',' << ms / steps;
    std::cout << ',' << profile.peak_device_bytes << ','
              << (free_before > free_after ? free_before - free_after : 0)
              << '\n';
  }
}
}  // namespace
int main(int argc, char** argv) {
  try {
    if (argc != 2)
      throw std::runtime_error(
          "usage: model_check output.bin|--bench|--affine-bench");
    if (std::string(argv[1]) == "--bench")
      Bench();
    else if (std::string(argv[1]) == "--affine-bench")
      AffineBench();
    else
      Check(argv[1]);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
