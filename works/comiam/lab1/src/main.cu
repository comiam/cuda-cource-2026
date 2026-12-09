#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr unsigned int block_size = 256;

struct Options {
  std::string input;
  std::string output;
  bool strided = false;
};

bool ParseOptions(int argc, char** argv, Options& options) {
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string flag = argv[i];
    const std::string value = argv[i + 1];
    if (flag == "--input") {
      options.input = value;
    } else if (flag == "--output") {
      options.output = value;
    } else if (flag == "--mode" && value == "noncoalesced") {
      options.strided = true;
    } else if (flag == "--mode" && value == "coalesced") {
      options.strided = false;
    } else {
      return false;
    }
  }
  return argc % 2 == 1 && !options.input.empty() && !options.output.empty();
}

bool ReadInput(const std::string& path, float& alpha,
               std::vector<float2>& input) {
  std::ifstream source(path);
  std::int64_t size = 0;
  if (!(source >> size >> alpha) || size <= 0 || size > (1 << 24)) {
    return false;
  }
  input.resize(static_cast<std::size_t>(size));
  for (auto& pair : input) {
    if (!(source >> pair.x >> pair.y)) {
      return false;
    }
  }
  std::string extra;
  return !(source >> extra);
}

__global__ void VectorOps(const float2* input, float3* output, std::size_t size,
                          float alpha, bool strided) {
  const unsigned int lane = threadIdx.x;
  // Transpose an 8-by-32 tile without changing which indices are visited.
  const unsigned int offset = strided ? (lane % 8) * 32 + lane / 8 : lane;
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * block_size + offset;
  if (index < size) {
    const float2 pair = input[index];
    output[index] = make_float3(pair.x + pair.y, fmaf(alpha, pair.x, pair.y),
                                fmaxf(0.0F, pair.x));
  }
}

template <class T>
struct DeviceBuffer {
  T* data = nullptr;

  ~DeviceBuffer() {
    if (data != nullptr) {
      cudaFree(data);
    }
  }
};

bool CudaOk(cudaError_t status) {
  if (status != cudaSuccess) {
    std::cerr << cudaGetErrorString(status) << '\n';
    return false;
  }
  return true;
}

bool Compute(const std::vector<float2>& input, std::vector<float3>& output,
             float alpha, bool strided) {
  DeviceBuffer<float2> device_input;
  DeviceBuffer<float3> device_output;
  const std::size_t input_bytes = input.size() * sizeof(float2);
  const std::size_t output_bytes = output.size() * sizeof(float3);
  if (!CudaOk(cudaMalloc(&device_input.data, input_bytes)) ||
      !CudaOk(cudaMalloc(&device_output.data, output_bytes)) ||
      !CudaOk(cudaMemcpy(device_input.data, input.data(), input_bytes,
                         cudaMemcpyHostToDevice))) {
    return false;
  }
  const auto blocks =
      static_cast<unsigned int>((input.size() + block_size - 1) / block_size);
  VectorOps<<<blocks, block_size>>>(device_input.data, device_output.data,
                                    input.size(), alpha, strided);
  return CudaOk(cudaGetLastError()) &&
         CudaOk(cudaMemcpy(output.data(), device_output.data, output_bytes,
                           cudaMemcpyDeviceToHost));
}

bool WriteOutput(const std::string& path, const std::vector<float3>& output) {
  std::ofstream file(path);
  file << std::setprecision(9);
  for (const auto& result : output) {
    file << result.x << ' ' << result.y << ' ' << result.z << '\n';
  }
  file.close();
  return static_cast<bool>(file);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--help") {
    std::cout << "Usage: submission --input FILE --output FILE "
                 "[--mode coalesced|noncoalesced]\n"
                 "Input: N alpha, followed by N x y pairs.\n"
                 "Output: x+y, alpha*x+y, max(0,x) for each pair.\n";
    return 0;
  }
  Options options;
  std::vector<float2> input;
  float alpha = 0.0F;
  if (!ParseOptions(argc, argv, options) ||
      !ReadInput(options.input, alpha, input)) {
    std::cerr << "Invalid arguments or input; see --help.\n";
    return 2;
  }
  std::vector<float3> output(input.size());
  if (!Compute(input, output, alpha, options.strided)) {
    return 1;
  }
  if (!WriteOutput(options.output, output)) {
    std::cerr << "Cannot write output.\n";
    return 1;
  }
  return 0;
}
