// ConvBlock — один свёрточный блок "Conv + bias + ReLU (+ опциональный
// MaxPool)", целиком на cuDNN (готовая операция, разрешённая заданием).
// Пять блоков сети (Conv1..Conv5) — пять экземпляров этого класса с разными
// размерами, см. Model в model.h/model.cu.
//
// Как и Mlp в Lab 4, блок не владеет памятью под свои веса/bias/градиенты —
// это срезы общего плоского массива параметров Model::d_params_ (смещения
// offset_conv*_w/b в common.h), переданные в Init указателями. Блок сам
// выделяет и освобождает только свои внутренние буферы активаций,
// нужные для backward (вход, пред-активация, выход ReLU, выход pooling).
#ifndef LAB5_CONV_BLOCK_H_
#define LAB5_CONV_BLOCK_H_

#include <cstddef>

#include "common.h"

class ConvBlock {
 public:
  // weight/bias — veса (out_c*in_c*kernel*kernel и out_c чисел
  // соответственно), weight_grad/bias_grad — их градиенты того же размера.
  // Все четыре указателя — срезы d_params_/d_grads_ модели, ConvBlock ими
  // не владеет.
  void Init(cudnnHandle_t handle, int max_batch, int in_c, int in_h, int in_w,
            int out_c, int kernel, int stride, int pad, bool use_pool,
            int pool_k, int pool_stride, float* weight, float* weight_grad,
            float* bias, float* bias_grad);
  ~ConvBlock();

  ConvBlock(const ConvBlock&) = delete;
  ConvBlock& operator=(const ConvBlock&) = delete;
  ConvBlock() = default;

  // x — вход (n_rows, in_c, in_h, in_w). workspace/workspace_bytes — буфер
  // под внутренние вычисления cuDNN; при use_shared_workspace == false
  // передавайте workspace = nullptr — блок сам сделает cudaMalloc/cudaFree
  // нужного размера на каждый вызов (см. common.h и README, "Профилирование
  // и оптимизация"). Возвращает выход блока.
  const float* Forward(const float* x, int n_rows, float* workspace,
                       std::size_t workspace_bytes);

  // dy — градиент по выходу блока. Должен вызываться сразу после Forward с
  // теми же n_rows. Возвращает градиент по входу блока (для предыдущего
  // слоя); weight_grad/bias_grad из Init заполняются внутри.
  const float* Backward(const float* dy, int n_rows, float* workspace,
                        std::size_t workspace_bytes);

  // Максимум из трёх workspace-размеров (forward, backward по весам,
  // backward по входу) на max_batch строк — используется моделью, чтобы
  // зарезервировать общий буфер нужного размера (use_shared_workspace == true).
  std::size_t MaxWorkspaceBytes() const;

  int out_channels() const { return out_c_; }
  int out_height() const { return use_pool_ ? pool_out_h_ : out_h_; }
  int out_width() const { return use_pool_ ? pool_out_w_ : out_w_; }

 private:
  // Создаёт и настраивает все cuDNN-дескрипторы (формы тензоров/фильтра,
  // параметры свёртки/активации/pooling) и фиксирует алгоритмы — вызывается
  // один раз из Init.
  void CreateCudnnDescriptors();
  // Выделяет собственные буферы активаций блока (z_/a_/p_ и их градиенты)
  // под max_batch строк — вызывается один раз из Init.
  void AllocateActivationBuffers(int max_batch);
  void SetDescriptorsForBatch(int n_rows);

  int in_c_ = 0, in_h_ = 0, in_w_ = 0;
  int out_c_ = 0, kernel_ = 0, stride_ = 0, pad_ = 0;
  bool use_pool_ = false;
  int pool_k_ = 0, pool_stride_ = 0;
  int out_h_ = 0, out_w_ = 0, pool_out_h_ = 0, pool_out_w_ = 0;

  cudnnHandle_t handle_ = nullptr;
  cudnnTensorDescriptor_t x_desc_ = nullptr;
  cudnnTensorDescriptor_t z_desc_ =
      nullptr;  // форма и conv-выхода, и post-ReLU
  cudnnTensorDescriptor_t p_desc_ = nullptr;  // форма после pooling, если есть
  cudnnTensorDescriptor_t bias_desc_ = nullptr;
  cudnnFilterDescriptor_t w_desc_ = nullptr;
  cudnnConvolutionDescriptor_t conv_desc_ = nullptr;
  cudnnActivationDescriptor_t act_desc_ = nullptr;
  cudnnPoolingDescriptor_t pool_desc_ = nullptr;

  cudnnConvolutionFwdAlgo_t fwd_algo_;
  cudnnConvolutionBwdFilterAlgo_t bwd_filter_algo_;
  cudnnConvolutionBwdDataAlgo_t bwd_data_algo_;
  std::size_t fwd_workspace_bytes_ = 0;
  std::size_t bwd_filter_workspace_bytes_ = 0;
  std::size_t bwd_data_workspace_bytes_ = 0;

  // Срезы Model::d_params_/d_grads_ — не владеем.
  float* weight_ = nullptr;
  float* weight_grad_ = nullptr;
  float* bias_ = nullptr;
  float* bias_grad_ = nullptr;

  // Свои буферы активаций — владеем, выделяем в Init, освобождаем в ~ConvBlock.
  float* z_ = nullptr;  // conv + bias, пред-активация
  float* a_ = nullptr;  // после ReLU
  float* p_ = nullptr;  // после pooling (только если use_pool_)
  float* d_z_ = nullptr;  // градиент по z (переиспользуется)
  float* d_a_ = nullptr;  // градиент по a (только если use_pool_)
  float* d_x_ = nullptr;  // градиент по входу блока

  const float* last_input_ = nullptr;
};

#endif  // LAB5_CONV_BLOCK_H_