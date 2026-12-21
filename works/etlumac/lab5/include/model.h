// Model — вся сеть: пять ConvBlock (cuDNN) -> flatten -> Linear1 ->
// LayerNorm -> ReLU -> Linear2 -> ReLU -> Linear3 -> softmax+cross-entropy.
// Точные размеры — в common.h (таблица архитектуры из lab5.md).
//
// Как и Mlp в Lab 4: все обучаемые параметры лежат в одном плоском массиве
// d_params_ (смещения — offset_conv1_w/.../offset_linear3_b в common.h),
// градиенты — в таком же по форме d_grads_, момент SGD — в d_velocity_.
// ConvBlock-и получают в Init срезы этих двух массивов и сами не владеют
// памятью под веса — см. conv_block.h. Линейные слои (cuBLAS) и LayerNorm
// читают/пишут в d_params_/d_grads_ напрямую по смещениям, отдельных
// классов под них не заводим — по той же причине, по которой в Lab 4 не
// было отдельного класса на каждый линейный слой MLP.
#ifndef LAB5_MODEL_H_
#define LAB5_MODEL_H_

#include "common.h"
#include "conv_block.h"

class Model {
 public:
  // max_batch — сколько строк вмещают предвыделенные буферы активаций.
  // Реальный n_rows на каждом шаге (например, последний неполный батч)
  // может быть меньше, но не больше max_batch.
  explicit Model(int max_batch);
  ~Model();

  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  // Случайная инициализация всех параметров (Kaiming/He для весов, нули для
  // bias и LayerNorm.beta, единицы для LayerNorm.gamma), детерминированная
  // при одинаковом seed.
  void InitRandom(unsigned seed);

  // Прямой проход. d_images — (n_rows, 3, 32, 32) на GPU, уже
  // нормализованные (см. cifar100_data.h). Возвращает логиты
  // (n_rows, num_classes).
  const float* Forward(const float* d_images, int n_rows);

  // Должен вызываться сразу после Forward с теми же n_rows. d_labels —
  // (n_rows) fine-метки на GPU. Возвращает средний по батчу loss.
  float ComputeLoss(const int* d_labels, int n_rows);

  // Должен вызываться сразу после ComputeLoss. Заполняет d_grads_
  // градиентами всех параметров (каждый backward перезаписывает свой
  // кусок d_grads_, так что обнулять его перед этим не нужно).
  void Backward(int n_rows);

  // Один шаг SGD с моментом по всем параметрам сети сразу (как SgdStep в
  // Lab 4, но на ~4.7 млн чисел одним вызовом).
  void SgdStep(float lr);

  // Предсказанные классы по последнему Forward. d_predictions — (n_rows) на
  // GPU.
  void Predict(int* d_predictions, int n_rows) const;

  // Сохранить/загрузить параметры в простом бинарном формате: 4 байта
  // num_params (для проверки, что чекпоинт от той же архитектуры), затем
  // num_params чисел float32 подряд, в порядке смещений из common.h.
  // false — если файл не удалось открыть, дочитать или число параметров не
  // совпало; по контракту это код возврата 2 (решение принимает main.cu).
  bool SaveCheckpoint(const char* path) const;
  bool LoadCheckpoint(const char* path);

  // Копирует градиенты всех параметров (после Backward) в host_grads —
  // буфер размера num_params, тот же порядок смещений, что в common.h.
  // Нужен для сверки с библиотечным (PyTorch) эталоном, которую отдельно
  // требует задание ("Как проверить модель"): см. tools/verify_vs_pytorch.cu
  // и tools/compare_with_pytorch.py. Не часть CLI-контракта.
  void CopyGradsToHost(float* host_grads) const;

 private:
  int max_batch_;

  float* d_params_ = nullptr;
  float* d_grads_ = nullptr;
  float* d_velocity_ = nullptr;  // момент SGD, тот же размер и порядок

  cudnnHandle_t cudnn_ = nullptr;
  cublasHandle_t cublas_ = nullptr;

  ConvBlock conv1_, conv2_, conv3_, conv4_, conv5_;

  // Общий workspace для cuDNN (use_shared_workspace == true); иначе
  // (false) остаётся nullptr, и каждый ConvBlock сам делает cudaMalloc на
  // каждый вызов — см. common.h, README.
  float* workspace_ = nullptr;
  std::size_t workspace_bytes_ = 0;

  // Активации плотной части сети, по одному явно названному буферу на
  // каждый промежуточный результат (max_batch_ строк) — так же, как
  // d_z1_/d_a1_/... в Mlp (Lab 4), просто длиннее цепочка.
  float* linear1_out_ = nullptr;  // вход LayerNorm, (max_batch_, linear1_out)
  float* layernorm_out_ = nullptr;  // вход ReLU1
  float* mean_cache_ = nullptr;  // (max_batch_) — для LayerNorm backward
  float* rstd_cache_ = nullptr;
  float* relu1_out_ = nullptr;        // вход Linear2
  float* linear2_out_ = nullptr;      // вход ReLU2
  float* relu2_out_ = nullptr;        // вход Linear3
  float* logits_ = nullptr;           // (max_batch_, num_classes)
  float* probs_ = nullptr;            // softmax, нужен backward-у
  float* per_sample_loss_ = nullptr;  // (max_batch_)

  // Градиенты той же плотной части, в обратном порядке.
  float* d_logits_ = nullptr;
  float* d_relu2_out_ = nullptr;
  float* d_linear2_out_ = nullptr;
  float* d_relu1_out_ = nullptr;
  float* d_layernorm_out_ = nullptr;
  float* d_linear1_out_ =
      nullptr;  // градиент по выходу Linear1 (= входу LayerNorm)
  float* d_flatten_ =
      nullptr;  // градиент по flatten-выходу Conv5, отдаётся conv5_.Backward

  const int* last_labels_ = nullptr;
  const float* last_flatten_ =
      nullptr;  // выход Conv5 (вход Linear1) из последнего Forward

  // Прямой/обратный проход одного линейного слоя Y = X @ W^T + b на cuBLAS.
  // Вывод формул — в model.cu, рядом с реализацией. Общие для Linear1/2/3,
  // чтобы не повторять один и тот же cublasSgemm три раза почти без
  // изменений.
  void LinearForward(const float* x, const float* w, const float* b, int n_rows,
                     int in_features, int out_features, float* y);
  void LinearBackward(const float* dy, const float* x, const float* w,
                      int n_rows, int in_features, int out_features, float* dw,
                      float* db, float* dx);
};

#endif  // LAB5_MODEL_H_