#include <cmath>
#include <utility>

#include "matmul_gpu.h"
#include "validation.h"

namespace {

struct DoubleMatrices {
  std::vector<double> h_a;
  std::vector<double> h_b;
  std::vector<double> h_c;
};

void Multiply(cublasHandle_t handle, double* d_storage, MatmulShape shape,
              DoubleMatrices& matrices) {
  double* d_a = d_storage;
  double* d_b = d_a + matrices.h_a.size();
  double* d_c = d_b + matrices.h_b.size();

  CheckCuda(
      cudaMemcpy(d_a, matrices.h_a.data(), matrices.h_a.size() * sizeof(double),
                 cudaMemcpyHostToDevice),
      "copy A");
  CheckCuda(
      cudaMemcpy(d_b, matrices.h_b.data(), matrices.h_b.size() * sizeof(double),
                 cudaMemcpyHostToDevice),
      "copy B");

  // Row-major буферы передаются в cuBLAS как B^T и A^T.
  const double alpha = 1.0;
  const double beta = 0.0;
  CheckCublas(
      cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, shape.n, shape.m, shape.k,
                  &alpha, d_b, shape.n, d_a, shape.k, &beta, d_c, shape.n),
      "cublasDgemm");

  CheckCuda(
      cudaMemcpy(matrices.h_c.data(), d_c, matrices.h_c.size() * sizeof(double),
                 cudaMemcpyDeviceToHost),
      "copy C");
}

}  // namespace

ReferenceMatrices ComputeReference(const InputMatrices& input,
                                   cublasHandle_t handle) {
  const MatmulShape shape = input.shape;
  DoubleMatrices matrices;
  matrices.h_a.assign(input.h_a.begin(), input.h_a.end());
  matrices.h_b.assign(input.h_b.begin(), input.h_b.end());
  matrices.h_c.resize(static_cast<std::size_t>(shape.m) * shape.n);

  double* d_storage = nullptr;
  const std::size_t count =
      matrices.h_a.size() + matrices.h_b.size() + matrices.h_c.size();
  CheckCuda(cudaMalloc(&d_storage, count * sizeof(double)), "cudaMalloc");
  ReferenceMatrices result;
  try {
    Multiply(handle, d_storage, shape, matrices);
    result.expected = matrices.h_c;

    for (double& value : matrices.h_a) {
      value = std::abs(value);
    }
    for (double& value : matrices.h_b) {
      value = std::abs(value);
    }

    Multiply(handle, d_storage, shape, matrices);
    result.magnitude = std::move(matrices.h_c);
  } catch (...) {
    ReportCudaStatus(cudaFree(d_storage), "cudaFree");
    throw;
  }
  CheckCuda(cudaFree(d_storage), "cudaFree");
  return result;
}
