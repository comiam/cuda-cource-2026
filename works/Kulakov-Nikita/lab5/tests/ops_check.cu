#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "ops.h"

namespace {
using lab5::Buffer;
void Compare(const std::vector<float>& a, const std::vector<float>& b,
             float tol) {
  if (a.size() != b.size()) throw std::runtime_error("size mismatch");
  float error = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
      throw std::runtime_error("nonfinite");
    error = std::max(error, std::abs(a[i] - b[i]));
  }
  std::cout << "max_abs_error=" << error << " tolerance=" << tol << '\n';
  if (error > tol) throw std::runtime_error("numeric mismatch");
}
struct Nonzero {
  __host__ __device__ bool operator()(int x) const { return x != 0; }
};
void CheckScan(const std::vector<int>& mask) {
  auto actual = lab5::CompactErrors(mask);
  std::vector<int> expected;
  if (!mask.empty()) {
    thrust::device_vector<int> device_mask(mask.begin(), mask.end()),
        output(mask.size());
    auto begin = thrust::make_counting_iterator(0);
    auto end = thrust::copy_if(thrust::device, begin, begin + mask.size(),
                               device_mask.begin(), output.begin(), Nonzero{});
    expected.resize(end - output.begin());
    thrust::copy(output.begin(), end, expected.begin());
  }
  if (actual != expected) throw std::runtime_error("compaction mismatch");
  std::cout << "scan n=" << mask.size() << " count=" << actual.size()
            << " ok\n";
}
void Write(std::ofstream& out, const std::vector<float>& v) {
  out.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(float));
}
void CheckOperations(const char* path) {
  constexpr int n = 3, d = 7;
  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> dist(-1, 1);
  std::vector<float> x(n * d), gamma(d), beta(d), dy(n * d), logits(n * 100);
  for (auto* v : {&x, &gamma, &beta, &dy, &logits}) {
    for (float& element : *v) element = dist(rng);
  }
  // Include large logits to exercise stable cross-entropy.
  logits[1] = 1000;
  logits[100 + 5] = -1000;
  std::vector<int> labels{0, 5, 99};
  Buffer<float> bx(n * d), bg(d), bb(d), by(n * d), bm(n), br(n), bdy(n * d),
      bdx(n * d), bdg(d), bdb(d), bz(n * 100), bp(n * 100), bl(n), bc(n * 100);
  Buffer<int> bt(n), pred(n);
  bx.Upload(x.data(), x.size());
  bg.Upload(gamma.data(), d);
  bb.Upload(beta.data(), d);
  bdy.Upload(dy.data(), dy.size());
  lab5::LayerNorm(bx.data(), bg.data(), bb.data(), by.data(), bm.data(),
                  br.data(), n, d);
  lab5::LayerNormBackward(bx.data(), bg.data(), bm.data(), br.data(),
                          bdy.data(), bdx.data(), bdg.data(), bdb.data(), n, d);
  auto y = by.Host(), dx = bdx.Host(), dg = bdg.Host(), db = bdb.Host();
  bz.Upload(logits.data(), logits.size());
  bt.Upload(labels.data(), n);
  lab5::CrossEntropy(bz.data(), bt.data(), bp.data(), bl.data(), bc.data(),
                     pred.data(), n);
  auto p = bp.Host(), loss = bl.Host(), grad = bc.Host();
  auto norm_objective = [&]() {
    bx.Upload(x.data(), x.size());
    bg.Upload(gamma.data(), d);
    bb.Upload(beta.data(), d);
    lab5::LayerNorm(bx.data(), bg.data(), bb.data(), by.data(), bm.data(),
                    br.data(), n, d);
    auto values = by.Host();
    double result = 0;
    for (int i = 0; i < n * d; ++i) result += values[i] * dy[i];
    return result;
  };
  constexpr float eps = 1e-3f;
  for (auto pair : {std::make_pair(&x, &dx), std::make_pair(&gamma, &dg),
                    std::make_pair(&beta, &db)}) {
    std::vector<float> numeric;
    for (float& v : *pair.first) {
      float old = v;
      v = old + eps;
      double plus = norm_objective();
      v = old - eps;
      double minus = norm_objective();
      v = old;
      numeric.push_back((plus - minus) / (2 * eps));
    }
    Compare(numeric, *pair.second, 1e-3f);
  }
  // Use a moderate-logit row for finite differences to avoid float
  // cancellation.
  auto ce_objective = [&]() {
    bz.Upload(logits.data(), logits.size());
    lab5::CrossEntropy(bz.data(), bt.data(), bp.data(), bl.data(), bc.data(),
                       pred.data(), n);
    return bl.Host()[2] / n;
  };
  std::vector<float> numeric, analytic;
  for (int j = 200; j < 300; ++j) {
    float old = logits[j];
    logits[j] = old + eps;
    double plus = ce_objective();
    logits[j] = old - eps;
    double minus = ce_objective();
    logits[j] = old;
    numeric.push_back((plus - minus) / (2 * eps));
    analytic.push_back(grad[j]);
  }
  Compare(numeric, analytic, 3e-4f);
  std::ofstream out(path, std::ios::binary);
  for (const auto* v :
       {&x, &gamma, &beta, &dy, &logits, &y, &dx, &dg, &db, &p, &loss, &grad})
    Write(out, *v);
  if (!out) throw std::runtime_error("write failed");
}
}  // namespace
int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::runtime_error("usage: ops_check output.bin");
    CheckOperations(argv[1]);
    CheckScan({});
    CheckScan(std::vector<int>(259, 0));
    CheckScan(std::vector<int>(259, 1));
    std::mt19937 rng(42);
    for (int n : {1, 127, 128, 129, 1027, 50003, 1000003}) {
      std::vector<int> mask(n);
      for (int& x : mask) x = rng() % 2;
      CheckScan(mask);
      auto begin = std::chrono::steady_clock::now();
      for (int i = 0; i < 10; ++i) lab5::CompactErrors(mask);
      double ms = std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - begin)
                      .count() /
                  10;
      std::cout << "compaction n=" << n << " mean_ms=" << ms << '\n';
    }
    std::cout << "ops_check: OK\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
