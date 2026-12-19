// MLP 1 -> 16 -> 1 для аппроксимации sin(x).
//
// Своё: распределение параметров, forward/backward (через ядра из kernels.h),
// MSE и шаг SGD, сохранение/загрузка весов.
// Из готового: только активация tanh и её backward — через cuDNN
// (Mlp::handle_, descriptors ниже). Матричных перемножений в cuBLAS/cuDNN
// не используем — при входе и выходе размера 1 "матричное умножение"
// сводится к простым Map/Reduce-ядрам (см. kernels.cu), это и проще для
// чтения, и не добавляет лишней библиотеки.
#ifndef LAB4_MLP_H_
#define LAB4_MLP_H_

#include <cudnn.h>

#include "common.h"

class Mlp {
 public:
  // max_batch — сколько строк вмещают предвыделенные буферы активаций.
  // Реальный размер батча на каждом шаге (n_rows) может быть меньше —
  // например, последний неполный батч — но не больше max_batch.
  explicit Mlp(int max_batch);
  ~Mlp();

  Mlp(const Mlp&) = delete;
  Mlp& operator=(const Mlp&) = delete;

  // Случайная инициализация параметров на CPU (детерминированная при
  // одинаковом seed) с последующей копией на GPU.
  void InitRandom(unsigned seed);

  // Прямой проход для n_rows <= max_batch. x и y_hat — указатели на GPU.
  // После вызова во внутренних буферах лежат Z1/A1, нужные для backward.
  void Forward(const float* d_x, int n_rows, float* d_y_hat);

  // Обратный проход. Требует, что перед этим был вызван Forward с теми же
  // d_x и n_rows (использует сохранённые внутри Z1/A1). d_y_hat — то, что
  // вернул Forward, d_y_true — цель на GPU. Результат — заполненный
  // d_grads_ (49 чисел, тот же порядок, что и d_params_, см. common.h).
  void Backward(const float* d_x, const float* d_y_hat, const float* d_y_true,
                int n_rows);

  // Один шаг mini-batch SGD: param -= lr * grad по всем 49 параметрам.
  // Вызывать после Backward.
  void SgdStep(float lr);

  // Сумма квадратов ошибок по батчу (не делённая на n_rows), с помощью
  // своего GPU Reduce. Используется и для обучения (чтобы не гонять лишний
  // раз Forward), и для отчёта о MSE на train/val/test.
  float SumSquaredError(const float* d_y_hat, const float* d_y_true,
                        int n_rows);

  // Сохранить/загрузить веса в простом текстовом формате (см. mlp.cu).
  // Возвращает false, если файл не удалось открыть или прочитать —
  // по контракту это должно привести к коду возврата 2 (неверные входные
  // данные), решение о exit() принимает main.cu.
  bool SaveCheckpoint(const char* path) const;
  bool LoadCheckpoint(const char* path);

 private:
  int max_batch_;

  // Параметры и их градиенты, по 49 float подряд (см. common.h).
  float* d_params_ = nullptr;
  float* d_grads_ = nullptr;

  // Буферы активаций и промежуточных градиентов, размер max_batch_ * ...
  float* d_z1_ = nullptr;  // до активации,  max_batch_ * hidden_dim
  float* d_a1_ = nullptr;  // после tanh,    max_batch_ * hidden_dim
  float* d_dout_ = nullptr;  // dL/dY,         max_batch_
  float* d_da1_ = nullptr;   // dL/dA1,        max_batch_ * hidden_dim
  float* d_dz1_ = nullptr;   // dL/dZ1,        max_batch_ * hidden_dim

  // Буфер для своего Reduce (одно число на GPU, переиспользуется).
  float* d_reduce_result_ = nullptr;

  // cuDNN: только для активации tanh (forward/backward).
  cudnnHandle_t handle_ = nullptr;
  cudnnTensorDescriptor_t hidden_desc_ = nullptr;
  cudnnActivationDescriptor_t act_desc_ = nullptr;

  // Выделить все device-буферы (параметры, градиенты, активации). Вынесено
  // из конструктора отдельным шагом, наряду с InitCudnn, чтобы не собирать
  // всю проверку ошибок CUDA/cuDNN в одной функции.
  void AllocateBuffers();

  // Создать cuDNN handle и дескрипторы, настроить tanh-активацию.
  void InitCudnn();

  // Обновить размеры дескриптора на текущий n_rows (разные для последнего
  // неполного батча).
  void SetHiddenDescriptor(int n_rows);
};

#endif  // LAB4_MLP_H_
