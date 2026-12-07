/**
 * @file gradcheck.cu
 * @brief One SGD step on a small batch, dumped for comparison with PyTorch,
 * plus central finite differences of the loss for every parameter.
 *
 * Usage: gradcheck <batch.txt> <dump.txt> <seed> <lr> <h>
 * batch.txt holds "x y" pairs already in network units (no normalization).
 * dump.txt gets one line per item, "<name> <values...>":
 *   params_before, pred, hidden, loss, grad, params_after, fd_grad.
 */

#include "kernels/mlp.h"

// CUDA runtime, standard library and the remaining project headers.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

#include "utils/cuda_utils.h"
#include "utils/data_io.h"
#include "utils/errors.h"

namespace lab4 {
namespace {

void WriteLine(std::FILE* file, const char* name,
               const std::vector<float>& values) {
  std::fprintf(file, "%s", name);
  for (const float value : values) {
    std::fprintf(file, " %.9g", value);
  }
  std::fprintf(file, "\n");
}

std::vector<float> CopyDevice(const float* d_ptr, int count,
                              cudaStream_t stream) {
  std::vector<float> host(count);
  CUDA_CHECK(cudaMemcpyAsync(host.data(), d_ptr, count * sizeof(float),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return host;
}

float LossAt(Mlp& mlp, const std::vector<float>& params, const float* d_x,
             const float* d_y, int n, float* d_loss) {
  mlp.SetParams(params);
  mlp.Forward(d_x, n);
  mlp.Loss(d_y, n, d_loss);
  return CopyDevice(d_loss, 1, mlp.Stream())[0];
}

// dL/dp_i ~ (L(p + h e_i) - L(p - h e_i)) / 2h for every parameter.
std::vector<float> FiniteDifferences(Mlp& mlp, const std::vector<float>& base,
                                     const float* d_x, const float* d_y, int n,
                                     float* d_loss, float h) {
  std::vector<float> fd(base.size());
  for (std::size_t i = 0; i < base.size(); ++i) {
    std::vector<float> shifted = base;
    shifted[i] = base[i] + h;
    const float plus = LossAt(mlp, shifted, d_x, d_y, n, d_loss);
    shifted[i] = base[i] - h;
    const float minus = LossAt(mlp, shifted, d_x, d_y, n, d_loss);
    fd[i] = (plus - minus) / (2.0f * h);
  }
  return fd;
}

int Run(const std::vector<std::string>& args) {
  if (args.size() != 5) {
    throw InputError("usage: gradcheck <batch.txt> <dump.txt> <seed> <lr> <h>");
  }
  const Points batch = ReadPoints(args[0]);
  const auto seed = static_cast<std::uint32_t>(std::stoul(args[2]));
  const float lr = std::stof(args[3]);
  const float h = std::stof(args[4]);
  const int n = static_cast<int>(batch.x.size());

  Mlp mlp(n);
  const cudaStream_t stream = mlp.Stream();
  DeviceFloats d_x(n);
  DeviceFloats d_y(n);
  DeviceFloats d_loss(1);
  d_x.CopyFromHost(batch.x, stream);
  d_y.CopyFromHost(batch.y, stream);
  const std::vector<float> before = InitParams(seed);
  mlp.SetParams(before);
  mlp.TrainStep(d_x.Get(), d_y.Get(), n, lr, d_loss.Get());

  std::FILE* file = std::fopen(args[1].c_str(), "w");
  if (file == nullptr) {
    throw RuntimeFailure("cannot write '" + args[1] + "'");
  }
  WriteLine(file, "params_before", before);
  WriteLine(file, "pred", CopyDevice(mlp.Prediction(), n, stream));
  WriteLine(file, "hidden", CopyDevice(mlp.Hidden(), n * hidden_size, stream));
  WriteLine(file, "loss", d_loss.CopyToHost(1, stream));
  WriteLine(file, "grad", mlp.Grads());
  WriteLine(file, "params_after", mlp.Params());
  WriteLine(
      file, "fd_grad",
      FiniteDifferences(mlp, before, d_x.Get(), d_y.Get(), n, d_loss.Get(), h));
  std::fclose(file);
  return EXIT_SUCCESS;
}

}  // namespace
}  // namespace lab4

int main(int argc, char** argv) {
  try {
    return lab4::Run(std::vector<std::string>(argv + 1, argv + argc));
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return EXIT_FAILURE;
  }
}
