// Общие вещи: проверка ошибок CUDA/cuDNN/cuBLAS, размеры сети и
// гиперпараметры обучения.
//
// Архитектура сети всегда одна и та же (AlexNet-style для CIFAR-100, см.
// задание Lab 5), поэтому все размеры и смещения параметров в плоском
// массиве — compile-time константы, а не параметры командной строки. CLI
// по контракту (SUBMISSION_CONTRACT.md) не принимает гиперпараметров
// обучения, так что эти константы — единственный источник истины и для
// кода, и для отчёта.
#ifndef LAB5_COMMON_H_
#define LAB5_COMMON_H_

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <cstdio>
#include <cstdlib>

// ---------------------------------------------------------------------
// Воспроизводимость и обучение (см. README, разделы "Параметры обучения" и
// "Профилирование и оптимизация")
// ---------------------------------------------------------------------

constexpr unsigned default_seed = 42;
constexpr int max_batch_size = 64;
constexpr int default_epochs = 15;
constexpr float default_lr = 0.001f;
constexpr float momentum = 0.9f;
// Ступенчатое затухание: lr /= lr_decay_factor каждые lr_decay_every_epochs
// эпох.
constexpr float lr_decay_factor = 5.0f;
constexpr int lr_decay_every_epochs = 6;
constexpr float layernorm_eps = 1e-5f;

// Чекпоинт хранит только параметры (не оптимизатор, не датасет) — см.
// Model::SaveCheckpoint в model.cu. Лимит задания — 128 МиБ, сеть занимает
// в FP32 около 18 МиБ, запас большой.
constexpr std::size_t max_checkpoint_bytes = 128ull * 1024 * 1024;

// true  — один workspace для cuDNN на всю модель, выделенный один раз и
//         переиспользуемый всеми свёрточными блоками;
// false — "наивный" режим: каждый cuDNN-вызов сам делает cudaMalloc/cudaFree
//         под свой workspace. Нужен только чтобы воспроизвести "до" для
//         отчёта (см. README, "Профилирование и оптимизация").
constexpr bool use_shared_workspace = true;

// ---------------------------------------------------------------------
// Архитектура (см. таблицу в lab5.md): вход 3x32x32, 100 классов
// ---------------------------------------------------------------------

constexpr int image_channels = 3;
constexpr int image_size = 32;
constexpr int num_classes = 100;

constexpr int conv1_out_c = 64, conv1_k = 3;   // 3x32x32 -> pool -> 64x16x16
constexpr int conv2_out_c = 192, conv2_k = 5;  // 64x16x16 -> pool -> 192x8x8
constexpr int conv3_out_c = 384, conv3_k = 3;  // 192x8x8 -> 384x8x8 (без pool)
constexpr int conv4_out_c = 256, conv4_k = 3;  // 384x8x8 -> 256x8x8 (без pool)
constexpr int conv5_out_c = 256, conv5_k = 3;  // 256x8x8 -> pool -> 256x4x4

constexpr int flatten_features = conv5_out_c * 4 * 4;  // 4096

constexpr int linear1_out =
    512;  // flatten_features -> 512, затем LayerNorm+ReLU
constexpr int linear2_out = 256;          // 512 -> 256, затем ReLU
constexpr int linear3_out = num_classes;  // 256 -> 100 логитов

// ---------------------------------------------------------------------
// Один плоский массив параметров d_params_ (и такой же формы d_grads_,
// d_velocity_ для момента SGD) — так же, как offset_w1/.../num_params в
// Lab 4: одно смещение на каждый вес/bias, посчитанное на этапе компиляции.
// Порядок смещений ниже — это и есть порядок обхода сети в Model::Forward.
// ---------------------------------------------------------------------

constexpr int ConvWeightCount(int out_c, int in_c, int k) {
  return out_c * in_c * k * k;
}

constexpr int offset_conv1_w = 0;
constexpr int offset_conv1_b =
    offset_conv1_w + ConvWeightCount(conv1_out_c, image_channels, conv1_k);
constexpr int offset_conv2_w = offset_conv1_b + conv1_out_c;
constexpr int offset_conv2_b =
    offset_conv2_w + ConvWeightCount(conv2_out_c, conv1_out_c, conv2_k);
constexpr int offset_conv3_w = offset_conv2_b + conv2_out_c;
constexpr int offset_conv3_b =
    offset_conv3_w + ConvWeightCount(conv3_out_c, conv2_out_c, conv3_k);
constexpr int offset_conv4_w = offset_conv3_b + conv3_out_c;
constexpr int offset_conv4_b =
    offset_conv4_w + ConvWeightCount(conv4_out_c, conv3_out_c, conv4_k);
constexpr int offset_conv5_w = offset_conv4_b + conv4_out_c;
constexpr int offset_conv5_b =
    offset_conv5_w + ConvWeightCount(conv5_out_c, conv4_out_c, conv5_k);
constexpr int offset_linear1_w = offset_conv5_b + conv5_out_c;
constexpr int offset_linear1_b =
    offset_linear1_w + flatten_features * linear1_out;
constexpr int offset_layernorm_gamma = offset_linear1_b + linear1_out;
constexpr int offset_layernorm_beta = offset_layernorm_gamma + linear1_out;
constexpr int offset_linear2_w = offset_layernorm_beta + linear1_out;
constexpr int offset_linear2_b = offset_linear2_w + linear1_out * linear2_out;
constexpr int offset_linear3_w = offset_linear2_b + linear2_out;
constexpr int offset_linear3_b = offset_linear3_w + linear2_out * linear3_out;
constexpr int num_params = offset_linear3_b + linear3_out;  // ~4.7 млн

// ---------------------------------------------------------------------
// Проверка ошибок — тем же способом, что в Lab 4: обычная inline-функция
// под макросом, а не развёрнутый if на каждом месте вызова.
// ---------------------------------------------------------------------

inline void CheckCuda(cudaError_t err, const char* file, int line) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error %s:%d: %s\n", file, line,
                 cudaGetErrorString(err));
    std::exit(1);
  }
}

inline void CheckCudnn(cudnnStatus_t status, const char* file, int line) {
  if (status != CUDNN_STATUS_SUCCESS) {
    std::fprintf(stderr, "cuDNN error %s:%d: %s\n", file, line,
                 cudnnGetErrorString(status));
    std::exit(1);
  }
}

inline void CheckCublas(cublasStatus_t status, const char* file, int line) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    std::fprintf(stderr, "cuBLAS error %s:%d: код %d\n", file, line,
                 static_cast<int>(status));
    std::exit(1);
  }
}

#define CUDA_CHECK(expr) CheckCuda((expr), __FILE__, __LINE__)
#define CUDNN_CHECK(expr) CheckCudnn((expr), __FILE__, __LINE__)
#define CUBLAS_CHECK(expr) CheckCublas((expr), __FILE__, __LINE__)

#endif  // LAB5_COMMON_H_