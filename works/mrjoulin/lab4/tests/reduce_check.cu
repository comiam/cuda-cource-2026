/**
 * @file reduce_check.cu
 * @brief Compares ReduceSum with thrust::reduce on several sizes.
 *
 * Sizes cover one element, an incomplete block, exactly one block, several
 * blocks and more elements than the 256-block first pass covers at once.
 * Inputs are uniform in [-1, 1] (mt19937, seed 2026). Thrust sums the same
 * floats in double. Exit code 0 when every case is within tolerance.
 */

#include "kernels/reduce.h"

// CUDA runtime, Thrust, standard library and the remaining project headers.
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/functional.h>
#include <thrust/reduce.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <random>
#include <vector>

#include "utils/cuda_utils.h"

namespace lab4 {
namespace {

constexpr double rel_tolerance = 1e-6;
constexpr std::uint32_t seed = 2026;
const int sizes[] = {1, 7, 255, 256, 257, 1000, 4096, 65536, 1000003};

struct CaseResult {
  double ours = 0.0;
  double reference = 0.0;
  double abs_sum = 0.0;
};

CaseResult RunCase(int n, float scale, std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> host(n);
  CaseResult result;
  for (float& value : host) {
    value = dist(rng);
    result.abs_sum += std::fabs(value);
  }
  DeviceFloats d_in(n);
  DeviceFloats d_partial(ReducePartialCount(n));
  DeviceFloats d_out(1);
  d_in.CopyFromHost(host, nullptr);
  ReduceSum(d_in.Get(), n, scale, d_partial.Get(), d_out.Get(), nullptr);
  result.ours = d_out.CopyToHost(1, nullptr)[0];

  const thrust::device_ptr<float> begin(d_in.Get());
  result.reference =
      scale * thrust::reduce(begin, begin + n, 0.0, thrust::plus<double>());
  result.abs_sum *= scale;
  return result;
}

int RunAll() {
  std::mt19937 rng(seed);
  int failures = 0;
  std::printf("%9s %6s %8s %14s %14s %10s\n", "n", "blocks", "scale", "ours",
              "thrust", "rel_err");
  for (const int n : sizes) {
    for (const float scale : {1.0f, 1.0f / static_cast<float>(n)}) {
      const CaseResult r = RunCase(n, scale, rng);
      // Error relative to sum |x|: the sum itself may be close to zero.
      const double rel_err = std::fabs(r.ours - r.reference) / r.abs_sum;
      const bool ok = rel_err <= rel_tolerance;
      failures += ok ? 0 : 1;
      std::printf("%9d %6d %8.2g %14.7g %14.7g %10.2e %s\n", n,
                  ReducePartialCount(n), scale, r.ours, r.reference, rel_err,
                  ok ? "ok" : "FAIL");
    }
  }
  std::printf("reduce_check: %d failures, tolerance %.0e of sum |x|\n",
              failures, rel_tolerance);
  return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace
}  // namespace lab4

int main() {
  try {
    return lab4::RunAll();
  } catch (const std::exception& error) {
    std::fprintf(stderr, "runtime error: %s\n", error.what());
    return EXIT_FAILURE;
  }
}
