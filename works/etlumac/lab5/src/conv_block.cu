// conv_block.cu — см. conv_block.h

#include <algorithm>

#include "conv_block.h"

namespace {

// use_shared_workspace == true: workspace уже выделен Model-ью на максимум
// среди всех блоков, просто его используем. use_shared_workspace == false:
// shared приходит как nullptr, и мы сами делаем cudaMalloc нужного размера
// под этот один вызов, а вызывающий код (Forward/Backward ниже) обязан
// потом освободить его через ReleaseWorkspace. Так напрямую видно, во что
// обходится "наивный" режим — лишний cudaMalloc/cudaFree на каждый
// cuDNN-вызов, см. README ("Профилирование и оптимизация").
float* AcquireWorkspace(float* shared, std::size_t bytes, bool* owns) {
  if (shared != nullptr || bytes == 0) {
    *owns = false;
    return shared;
  }
  float* ptr = nullptr;
  CUDA_CHECK(cudaMalloc(&ptr, bytes));
  *owns = true;
  return ptr;
}

void ReleaseWorkspace(float* ptr, bool owns) {
  if (owns) {
    CUDA_CHECK(cudaFree(ptr));
  }
}

}  // namespace

void ConvBlock::Init(cudnnHandle_t handle, int max_batch, int in_c, int in_h,
                     int in_w, int out_c, int kernel, int stride, int pad,
                     bool use_pool, int pool_k, int pool_stride, float* weight,
                     float* weight_grad, float* bias, float* bias_grad) {
  handle_ = handle;
  in_c_ = in_c;
  in_h_ = in_h;
  in_w_ = in_w;
  out_c_ = out_c;
  kernel_ = kernel;
  stride_ = stride;
  pad_ = pad;
  use_pool_ = use_pool;
  pool_k_ = pool_k;
  pool_stride_ = pool_stride;
  weight_ = weight;
  weight_grad_ = weight_grad;
  bias_ = bias;
  bias_grad_ = bias_grad;

  out_h_ = (in_h_ + 2 * pad_ - kernel_) / stride_ + 1;
  out_w_ = (in_w_ + 2 * pad_ - kernel_) / stride_ + 1;
  if (use_pool_) {
    pool_out_h_ = (out_h_ - pool_k_) / pool_stride_ + 1;
    pool_out_w_ = (out_w_ - pool_k_) / pool_stride_ + 1;
  } else {
    pool_out_h_ = out_h_;
    pool_out_w_ = out_w_;
  }

  CreateCudnnDescriptors();
  SetDescriptorsForBatch(
      max_batch);  // заодно считает *_workspace_bytes_ для max_batch
  AllocateActivationBuffers(max_batch);
}

void ConvBlock::CreateCudnnDescriptors() {
  CUDNN_CHECK(cudnnCreateTensorDescriptor(&x_desc_));
  CUDNN_CHECK(cudnnCreateTensorDescriptor(&z_desc_));
  CUDNN_CHECK(cudnnCreateTensorDescriptor(&bias_desc_));
  CUDNN_CHECK(cudnnCreateFilterDescriptor(&w_desc_));
  CUDNN_CHECK(cudnnCreateConvolutionDescriptor(&conv_desc_));
  CUDNN_CHECK(cudnnCreateActivationDescriptor(&act_desc_));
  if (use_pool_) {
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&p_desc_));
    CUDNN_CHECK(cudnnCreatePoolingDescriptor(&pool_desc_));
  }

  CUDNN_CHECK(cudnnSetFilter4dDescriptor(w_desc_, CUDNN_DATA_FLOAT,
                                         CUDNN_TENSOR_NCHW, out_c_, in_c_,
                                         kernel_, kernel_));
  CUDNN_CHECK(cudnnSetConvolution2dDescriptor(
      conv_desc_, pad_, pad_, stride_, stride_, 1, 1, CUDNN_CROSS_CORRELATION,
      CUDNN_DATA_FLOAT));
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(bias_desc_, CUDNN_TENSOR_NCHW,
                                         CUDNN_DATA_FLOAT, 1, out_c_, 1, 1));
  CUDNN_CHECK(cudnnSetActivationDescriptor(act_desc_, CUDNN_ACTIVATION_RELU,
                                           CUDNN_NOT_PROPAGATE_NAN, 0.0));
  if (use_pool_) {
    CUDNN_CHECK(cudnnSetPooling2dDescriptor(
        pool_desc_, CUDNN_POOLING_MAX, CUDNN_NOT_PROPAGATE_NAN, pool_k_,
        pool_k_, 0, 0, pool_stride_, pool_stride_));
  }

  // Фиксированные, широко поддерживаемые алгоритмы. Подбор "лучшего"
  // алгоритма под конкретный GPU (cudnnGetConvolutionForwardAlgorithm_v7)
  // оставлен как возможное развитие — см. README.
  fwd_algo_ = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
  bwd_filter_algo_ = CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1;
  bwd_data_algo_ = CUDNN_CONVOLUTION_BWD_DATA_ALGO_1;
}

void ConvBlock::AllocateActivationBuffers(int max_batch) {
  std::size_t z_count =
      static_cast<std::size_t>(max_batch) * out_c_ * out_h_ * out_w_;
  CUDA_CHECK(cudaMalloc(&z_, z_count * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&a_, z_count * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_z_, z_count * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_x_, static_cast<std::size_t>(max_batch) * in_c_ *
                                   in_h_ * in_w_ * sizeof(float)));
  if (use_pool_) {
    std::size_t p_count = static_cast<std::size_t>(max_batch) * out_c_ *
                          pool_out_h_ * pool_out_w_;
    CUDA_CHECK(cudaMalloc(&p_, p_count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_a_, z_count * sizeof(float)));
  }
}

ConvBlock::~ConvBlock() {
  cudaFree(z_);
  cudaFree(a_);
  cudaFree(p_);
  cudaFree(d_z_);
  cudaFree(d_a_);
  cudaFree(d_x_);

  if (x_desc_) cudnnDestroyTensorDescriptor(x_desc_);
  if (z_desc_) cudnnDestroyTensorDescriptor(z_desc_);
  if (p_desc_) cudnnDestroyTensorDescriptor(p_desc_);
  if (bias_desc_) cudnnDestroyTensorDescriptor(bias_desc_);
  if (w_desc_) cudnnDestroyFilterDescriptor(w_desc_);
  if (conv_desc_) cudnnDestroyConvolutionDescriptor(conv_desc_);
  if (act_desc_) cudnnDestroyActivationDescriptor(act_desc_);
  if (pool_desc_) cudnnDestroyPoolingDescriptor(pool_desc_);
}

void ConvBlock::SetDescriptorsForBatch(int n_rows) {
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(x_desc_, CUDNN_TENSOR_NCHW,
                                         CUDNN_DATA_FLOAT, n_rows, in_c_, in_h_,
                                         in_w_));
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(z_desc_, CUDNN_TENSOR_NCHW,
                                         CUDNN_DATA_FLOAT, n_rows, out_c_,
                                         out_h_, out_w_));
  if (use_pool_) {
    CUDNN_CHECK(cudnnSetTensor4dDescriptor(p_desc_, CUDNN_TENSOR_NCHW,
                                           CUDNN_DATA_FLOAT, n_rows, out_c_,
                                           pool_out_h_, pool_out_w_));
  }

  // Размер workspace зависит от n_rows (батч — часть тензорных дескрипторов
  // выше), поэтому перезапрашиваем его на каждый вызов, а не один раз в
  // Init для max_batch: на последнем неполном батче эпохи n_rows < max_batch,
  // и передавать cuDNN workspaceSizeInBytes, посчитанный для другой
  // конфигурации тензоров, чем та, что сейчас стоит в дескрипторах, —
  // некорректное использование API (и на практике ловится как
  // CUDNN_STATUS_BAD_PARAM прямо в cudnnConvolutionBackwardData). Сам запрос
  // размера — это только обращение к cuDNN, без выделения памяти, так что
  // делать его на каждый Forward/Backward дёшево.
  CUDNN_CHECK(cudnnGetConvolutionForwardWorkspaceSize(
      handle_, x_desc_, w_desc_, conv_desc_, z_desc_, fwd_algo_,
      &fwd_workspace_bytes_));
  CUDNN_CHECK(cudnnGetConvolutionBackwardFilterWorkspaceSize(
      handle_, x_desc_, z_desc_, conv_desc_, w_desc_, bwd_filter_algo_,
      &bwd_filter_workspace_bytes_));
  CUDNN_CHECK(cudnnGetConvolutionBackwardDataWorkspaceSize(
      handle_, w_desc_, z_desc_, conv_desc_, x_desc_, bwd_data_algo_,
      &bwd_data_workspace_bytes_));
}

const float* ConvBlock::Forward(const float* x, int n_rows, float* workspace,
                                std::size_t workspace_bytes) {
  (void)workspace_bytes;
  SetDescriptorsForBatch(n_rows);
  last_input_ = x;

  const float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;

  bool owns_ws = false;
  float* ws = AcquireWorkspace(workspace, fwd_workspace_bytes_, &owns_ws);
  CUDNN_CHECK(cudnnConvolutionForward(
      handle_, &alpha, x_desc_, x, w_desc_, weight_, conv_desc_, fwd_algo_, ws,
      fwd_workspace_bytes_, &beta0, z_desc_, z_));
  ReleaseWorkspace(ws, owns_ws);

  CUDNN_CHECK(
      cudnnAddTensor(handle_, &alpha, bias_desc_, bias_, &beta1, z_desc_, z_));
  CUDNN_CHECK(cudnnActivationForward(handle_, act_desc_, &alpha, z_desc_, z_,
                                     &beta0, z_desc_, a_));

  if (use_pool_) {
    CUDNN_CHECK(cudnnPoolingForward(handle_, pool_desc_, &alpha, z_desc_, a_,
                                    &beta0, p_desc_, p_));
    return p_;
  }
  return a_;
}

const float* ConvBlock::Backward(const float* dy, int n_rows, float* workspace,
                                 std::size_t workspace_bytes) {
  (void)workspace_bytes;
  const float alpha = 1.0f, beta0 = 0.0f;
  const float* grad_wrt_activation = dy;

  if (use_pool_) {
    CUDNN_CHECK(cudnnPoolingBackward(handle_, pool_desc_, &alpha, p_desc_, p_,
                                     p_desc_, dy, z_desc_, a_, &beta0, z_desc_,
                                     d_a_));
    grad_wrt_activation = d_a_;
  }

  CUDNN_CHECK(cudnnActivationBackward(handle_, act_desc_, &alpha, z_desc_, a_,
                                      z_desc_, grad_wrt_activation, z_desc_, z_,
                                      &beta0, z_desc_, d_z_));

  bool owns_filter_ws = false;
  float* ws_filter =
      AcquireWorkspace(workspace, bwd_filter_workspace_bytes_, &owns_filter_ws);
  CUDNN_CHECK(cudnnConvolutionBackwardFilter(
      handle_, &alpha, x_desc_, last_input_, z_desc_, d_z_, conv_desc_,
      bwd_filter_algo_, ws_filter, bwd_filter_workspace_bytes_, &beta0, w_desc_,
      weight_grad_));
  ReleaseWorkspace(ws_filter, owns_filter_ws);

  CUDNN_CHECK(cudnnConvolutionBackwardBias(handle_, &alpha, z_desc_, d_z_,
                                           &beta0, bias_desc_, bias_grad_));

  bool owns_data_ws = false;
  float* ws_data =
      AcquireWorkspace(workspace, bwd_data_workspace_bytes_, &owns_data_ws);
  CUDNN_CHECK(cudnnConvolutionBackwardData(
      handle_, &alpha, w_desc_, weight_, z_desc_, d_z_, conv_desc_,
      bwd_data_algo_, ws_data, bwd_data_workspace_bytes_, &beta0, x_desc_,
      d_x_));
  ReleaseWorkspace(ws_data, owns_data_ws);

  return d_x_;
}

std::size_t ConvBlock::MaxWorkspaceBytes() const {
  return std::max({fwd_workspace_bytes_, bwd_filter_workspace_bytes_,
                   bwd_data_workspace_bytes_});
}