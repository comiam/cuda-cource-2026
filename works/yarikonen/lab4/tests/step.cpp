#include <iomanip>
#include <iostream>
#include <vector>

#include "model.h"
#include "operations.h"

namespace {

void Print(const float *d_ptr, int n) {
  std::vector<float> h_values(n);
  CudaCheck(cudaMemcpy(h_values.data(), d_ptr, n * sizeof(float),
                       cudaMemcpyDeviceToHost),
            "read");
  for (float value : h_values) {
    std::cout << value << ' ';
  }
  std::cout << '\n';
}

void Dump(const Parameters &p) {
  Print(p.d_w1.data, hidden_size);
  Print(p.d_b1.data, hidden_size);
  Print(p.d_w2.data, hidden_size);
  Print(p.d_b2.data, 1);
}

void Copy(float *d_ptr, const std::vector<float> &h_values) {
  CudaCheck(cudaMemcpy(d_ptr, h_values.data(), h_values.size() * sizeof(float),
                       cudaMemcpyHostToDevice),
            "copy");
}

void SetWeights(Parameters &p) {
  for (float *d_ptr : {p.d_w1.data, p.d_b1.data, p.d_w2.data, p.d_b2.data}) {
    std::vector<float> h_values(d_ptr == p.d_b2.data ? 1 : hidden_size);
    for (float &value : h_values) {
      std::cin >> value;
    }
    Copy(d_ptr, h_values);
  }
}

}  // namespace

int main() {
  int n;
  if (!(std::cin >> n) || n < 1 || n > 4096) {
    return 2;
  }
  std::cout << std::setprecision(9);
  Parameters p, grad;
  InitParameters(p, 42);
  Dump(p);
  TanhLayer layer;
  layer.Init();
  Buffers buf(n);
  DeviceMemory d_x(n), d_y(n), d_loss(1);
  std::vector<float> h_x(n), h_y(n);
  for (int i = 0; i < n; ++i) {
    std::cin >> h_x[i] >> h_y[i];
  }
  Copy(d_x.data, h_x);
  Copy(d_y.data, h_y);
  int trials;
  std::cin >> trials;
  for (int k = 0; k <= trials; ++k) {
    if (k > 0) {
      SetWeights(p);
    }
    Forward(p, layer, buf, d_x.data, n);
    ComputeMse(buf.d_prediction.data, d_y.data, buf.d_errors.data,
               buf.d_grad_y.data, buf.d_partial.data, d_loss.data, n);
    Print(d_loss.data, 1);
    if (k == 0) {
      Print(buf.d_prediction.data, n);
      Backward(p, layer, buf, d_x.data, grad, n);
      Dump(grad);
      Update(p, grad, 0.03f);
      Dump(p);
    }
  }
  return std::cin ? 0 : 2;
}
