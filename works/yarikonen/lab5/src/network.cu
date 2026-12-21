#include <algorithm>
#include <cmath>
#include <random>

#include "network.h"
#include "ops.h"

namespace {
constexpr float one = 1.0f;
constexpr float zero = 0.0f;

void Linear(cublasHandle_t handle, int n, int in, int out, const float *x,
            const float *w, float *y) {
  Check(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &one, w, in,
                    x, in, &zero, y, out));
}
void LinearGrad(cublasHandle_t handle, int n, int in, int out, const float *x,
                const float *w, const float *dy, float *dw, float *dx) {
  Check(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, in, out, n, &one, x, in,
                    dy, out, &zero, dw, in));
  Check(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, in, n, out, &one, w, in,
                    dy, out, &zero, dx, in));
}

__global__ void AddBias(float *logits, const float *bias) {
  logits[blockIdx.x * classes + threadIdx.x] += bias[threadIdx.x];
}
__global__ void BiasGrad(const float *grad, float *db, int n) {
  int j = threadIdx.x;
  float sum = 0;
  for (int i = 0; i < n; ++i) {
    sum += grad[i * classes + j];
  }
  db[j] = sum;
}

void Fill(std::vector<float> &values, int offset, int in, int out,
          std::mt19937 &gen) {
  std::normal_distribution<float> dist(0.0f, sqrtf(2.0f / in));
  for (int i = 0; i < in * out; ++i) {
    values[offset + i] = dist(gen);
  }
}
}  // namespace

void Conv::Init(int in, int out, int size, int stride, int capacity,
                int &count) {
  channels = in;
  filters = out;
  side = size;
  pool = stride;
  offset = count;
  count += in * out * 9;
  Check(cudnnCreateTensorDescriptor(&input));
  Check(cudnnCreateTensorDescriptor(&output));
  Check(cudnnCreateFilterDescriptor(&kernel));
  Check(cudnnCreateConvolutionDescriptor(&conv));
  Check(cudnnSetFilter4dDescriptor(kernel, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW,
                                   out, in, 3, 3));
  Check(cudnnSetConvolution2dDescriptor(
      conv, 1, 1, 1, 1, 1, 1, CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
  int elements = capacity * out * (side / pool) * (side / pool);
  d_out.Init(elements);
  d_grad.Init(elements);
  if (pool == 2) {
    d_arg.Init(elements);
  }
}
void Conv::SetBatch(int n) {
  Check(cudnnSetTensor4dDescriptor(input, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
                                   n, channels, side, side));
  Check(cudnnSetTensor4dDescriptor(output, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
                                   n, filters, side, side));
}
Conv::~Conv() {
  if (input) {
    cudnnDestroyTensorDescriptor(input);
  }
  if (output) {
    cudnnDestroyTensorDescriptor(output);
  }
  if (kernel) {
    cudnnDestroyFilterDescriptor(kernel);
  }
  if (conv) {
    cudnnDestroyConvolutionDescriptor(conv);
  }
}

void Net::Init(int capacity, int seed) {
  Check(cudnnCreate(&dnn));
  Check(cublasCreate(&blas));
  Check(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH));
  layers[0].Init(3, 16, 32, 2, capacity, count);
  layers[1].Init(16, 32, 16, 2, capacity, count);
  layers[2].Init(32, 48, 8, 1, capacity, count);
  layers[3].Init(48, 48, 8, 1, capacity, count);
  layers[4].Init(48, 48, 8, 2, capacity, count);
  fc1 = count;
  gamma = fc1 + flat * features;
  beta = gamma + features;
  fc2 = beta + features;
  fc3 = fc2 + features * features;
  bias = fc3 + features * classes;
  count = bias + classes;
  for (Buffer *buffer : {&d_weights, &d_grads, &d_first, &d_second}) {
    buffer->Init(count);
  }
  for (Buffer *buffer : {&d_hidden, &d_fc, &d_norm, &d_grad_fc, &d_grad_hidden,
                         &d_grad_linear}) {
    buffer->Init(capacity * features);
  }
  for (Buffer *buffer : {&d_y, &d_loss, &d_pred, &d_inv}) {
    buffer->Init(capacity);
  }
  d_logits.Init(capacity * classes);
  d_grad_logits.Init(capacity * classes);
  d_x.Init(capacity * pixels);
  d_temp.Init(capacity * 16 * 32 * 32);
  Reset(seed);
}
void Net::Reset(int seed) {
  std::mt19937 gen(seed);
  std::vector<float> values(count);
  for (auto &l : layers) {
    Fill(values, l.offset, l.channels * 9, l.filters, gen);
  }
  Fill(values, fc1, flat, features, gen);
  std::fill(values.begin() + gamma, values.begin() + beta, 1.0f);
  Fill(values, fc2, features, features, gen);
  Fill(values, fc3, features, classes, gen);
  Check(cudaMemcpy(d_weights.data, values.data(), count * sizeof(float),
                   cudaMemcpyHostToDevice));
  Check(cudaMemset(d_first.data, 0, count * sizeof(float)));
  Check(cudaMemset(d_second.data, 0, count * sizeof(float)));
}
Net::~Net() {
  if (blas) {
    cublasDestroy(blas);
  }
  if (dnn) {
    cudnnDestroy(dnn);
  }
}

void Net::Forward(int n) {
  float *w = d_weights.data;
  float *x = d_x.data;
  for (auto &l : layers) {
    l.SetBatch(n);
    Check(cudnnConvolutionForward(dnn, &one, l.input, x, l.kernel, w + l.offset,
                                  l.conv,
                                  CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM,
                                  nullptr, 0, &zero, l.output, d_temp.data));
    int size = n * l.filters * (l.side / l.pool) * (l.side / l.pool);
    Activate(d_temp.data, l.d_out.data, l.d_arg.data, l.side, l.pool, size);
    x = l.d_out.data;
  }
  Linear(blas, n, flat, features, x, w + fc1, d_temp.data);
  Normalize(d_temp.data, w + gamma, w + beta, d_norm.data, d_inv.data,
            d_hidden.data, n);
  Linear(blas, n, features, features, d_hidden.data, w + fc2, d_fc.data);
  Activate(d_fc.data, d_fc.data, nullptr, 1, 1, n * features);
  Linear(blas, n, features, classes, d_fc.data, w + fc3, d_logits.data);
  AddBias<<<n, classes>>>(d_logits.data, w + bias);
  Check(cudaGetLastError());
}
void Net::Loss(int n) {
  Classify(d_logits.data, d_y.data, d_loss.data, d_pred.data,
           d_grad_logits.data, n);
}
void Net::LinearBackward(int n) {
  float *w = d_weights.data;
  float *g = d_grads.data;
  BiasGrad<<<1, classes>>>(d_grad_logits.data, g + bias, n);
  Check(cudaGetLastError());
  LinearGrad(blas, n, features, classes, d_fc.data, w + fc3, d_grad_logits.data,
             g + fc3, d_grad_fc.data);
  ActivationGrad(d_grad_fc.data, d_fc.data, d_grad_fc.data, 1, 1, n * features);
  LinearGrad(blas, n, features, features, d_hidden.data, w + fc2,
             d_grad_fc.data, g + fc2, d_grad_hidden.data);
  ActivationGrad(d_grad_hidden.data, d_hidden.data, d_grad_hidden.data, 1, 1,
                 n * features);
  NormGrad(d_grad_hidden.data, d_norm.data, d_inv.data, w + gamma,
           d_grad_linear.data, g + gamma, g + beta, n);
  LinearGrad(blas, n, flat, features, layers[4].d_out.data, w + fc1,
             d_grad_linear.data, g + fc1, layers[4].d_grad.data);
}
void Net::Backward(int n) {
  LinearBackward(n);
  for (int i = 4; i >= 0; --i) {
    Conv &l = layers[i];
    float *x = i == 0 ? d_x.data : layers[i - 1].d_out.data;
    int size = n * l.filters * (l.side / l.pool) * (l.side / l.pool);
    float *arg = l.pool == 2 ? l.d_arg.data : l.d_out.data;
    ActivationGrad(l.d_grad.data, arg, d_temp.data, l.side, l.pool, size);
    Check(cudnnConvolutionBackwardFilter(
        dnn, &one, l.input, x, l.output, d_temp.data, l.conv,
        CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0, nullptr, 0, &zero, l.kernel,
        d_grads.data + l.offset));
    if (i > 0) {
      Check(cudnnConvolutionBackwardData(
          dnn, &one, l.kernel, d_weights.data + l.offset, l.output, d_temp.data,
          l.conv, CUDNN_CONVOLUTION_BWD_DATA_ALGO_0, nullptr, 0, &zero, l.input,
          layers[i - 1].d_grad.data));
    }
  }
}
