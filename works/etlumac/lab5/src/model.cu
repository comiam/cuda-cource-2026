#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "kernels.h"
#include "model.h"

Model::Model(int max_batch) : max_batch_(max_batch) {
  CUDA_CHECK(cudaMalloc(&d_params_, num_params * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_grads_, num_params * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_velocity_, num_params * sizeof(float)));
  CUDA_CHECK(cudaMemset(d_velocity_, 0, num_params * sizeof(float)));

  CUDNN_CHECK(cudnnCreate(&cudnn_));
  CUBLAS_CHECK(cublasCreate(&cublas_));

  // --- свёрточная часть: каждый ConvBlock получает срез d_params_/d_grads_
  // по смещению из common.h, своей памяти под веса не держит.
  conv1_.Init(cudnn_, max_batch_, image_channels, image_size, image_size,
              conv1_out_c, conv1_k, /*stride=*/1, /*pad=*/1, /*use_pool=*/true,
              /*pool_k=*/2, /*pool_stride=*/2, d_params_ + offset_conv1_w,
              d_grads_ + offset_conv1_w, d_params_ + offset_conv1_b,
              d_grads_ + offset_conv1_b);
  // Пространственные размеры каждого следующего блока берём из выхода
  // предыдущего (conv*_.out_height()/out_width()), а не магическими
  // числами — так таблица архитектуры в common.h остаётся единственным
  // источником истины и для каналов, и для размеров карты признаков.
  conv2_.Init(cudnn_, max_batch_, conv1_out_c, conv1_.out_height(),
              conv1_.out_width(), conv2_out_c, conv2_k, 1, 2, true, 2, 2,
              d_params_ + offset_conv2_w, d_grads_ + offset_conv2_w,
              d_params_ + offset_conv2_b, d_grads_ + offset_conv2_b);
  conv3_.Init(cudnn_, max_batch_, conv2_out_c, conv2_.out_height(),
              conv2_.out_width(), conv3_out_c, conv3_k, 1, 1, false, 0, 0,
              d_params_ + offset_conv3_w, d_grads_ + offset_conv3_w,
              d_params_ + offset_conv3_b, d_grads_ + offset_conv3_b);
  conv4_.Init(cudnn_, max_batch_, conv3_out_c, conv3_.out_height(),
              conv3_.out_width(), conv4_out_c, conv4_k, 1, 1, false, 0, 0,
              d_params_ + offset_conv4_w, d_grads_ + offset_conv4_w,
              d_params_ + offset_conv4_b, d_grads_ + offset_conv4_b);
  conv5_.Init(cudnn_, max_batch_, conv4_out_c, conv4_.out_height(),
              conv4_.out_width(), conv5_out_c, conv5_k, 1, 1, true, 2, 2,
              d_params_ + offset_conv5_w, d_grads_ + offset_conv5_w,
              d_params_ + offset_conv5_b, d_grads_ + offset_conv5_b);

  // flatten_features в common.h посчитан вручную (conv5_out_c * 4 * 4) из
  // той же таблицы архитектуры — на случай, если кто-то поменяет kernel/pad
  // одного из блоков и забудет обновить common.h, проверяем это здесь, а не
  // ловим порчу памяти в Linear1 позже.
  int actual_flatten =
      conv5_.out_channels() * conv5_.out_height() * conv5_.out_width();
  if (actual_flatten != flatten_features) {
    std::fprintf(stderr,
                 "flatten_features в common.h (%d) не совпадает с реальным "
                 "выходом Conv5 (%d) — обновите common.h\n",
                 flatten_features, actual_flatten);
    std::exit(1);
  }

  if (use_shared_workspace) {
    workspace_bytes_ =
        std::max({conv1_.MaxWorkspaceBytes(), conv2_.MaxWorkspaceBytes(),
                  conv3_.MaxWorkspaceBytes(), conv4_.MaxWorkspaceBytes(),
                  conv5_.MaxWorkspaceBytes()});
    if (workspace_bytes_ > 0) {
      CUDA_CHECK(cudaMalloc(&workspace_, workspace_bytes_));
    }
  }
  // Иначе (наивный режим) workspace_ остаётся nullptr, и каждый ConvBlock
  // сам выделяет/освобождает свой workspace на каждый вызов (см.
  // conv_block.cu).

  // --- активации и градиенты плотной части ---
  std::size_t b = static_cast<std::size_t>(max_batch_);
  CUDA_CHECK(cudaMalloc(&linear1_out_, b * linear1_out * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&layernorm_out_, b * linear1_out * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&mean_cache_, b * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&rstd_cache_, b * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&relu1_out_, b * linear1_out * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&linear2_out_, b * linear2_out * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&relu2_out_, b * linear2_out * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&logits_, b * linear3_out * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&probs_, b * linear3_out * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&per_sample_loss_, b * sizeof(float)));

  CUDA_CHECK(cudaMalloc(&d_logits_, b * linear3_out * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_relu2_out_, b * linear2_out * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_linear2_out_, b * linear2_out * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_relu1_out_, b * linear1_out * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_layernorm_out_, b * linear1_out * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_linear1_out_, b * linear1_out * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_flatten_, b * flatten_features * sizeof(float)));
}

Model::~Model() {
  cudaFree(d_params_);
  cudaFree(d_grads_);
  cudaFree(d_velocity_);
  cudaFree(workspace_);

  cudaFree(linear1_out_);
  cudaFree(layernorm_out_);
  cudaFree(mean_cache_);
  cudaFree(rstd_cache_);
  cudaFree(relu1_out_);
  cudaFree(linear2_out_);
  cudaFree(relu2_out_);
  cudaFree(logits_);
  cudaFree(probs_);
  cudaFree(per_sample_loss_);

  cudaFree(d_logits_);
  cudaFree(d_relu2_out_);
  cudaFree(d_linear2_out_);
  cudaFree(d_relu1_out_);
  cudaFree(d_layernorm_out_);
  cudaFree(d_linear1_out_);
  cudaFree(d_flatten_);

  cublasDestroy(cublas_);
  cudnnDestroy(cudnn_);
}

void Model::InitRandom(unsigned seed) {
  std::mt19937 rng(seed);
  std::vector<float> h(num_params, 0.0f);  // bias и LayerNorm.beta остаются 0

  auto fill_kaiming = [&](int offset, int count, int fan_in) {
    float std_dev = std::sqrt(2.0f / static_cast<float>(fan_in));
    std::normal_distribution<float> dist(0.0f, std_dev);
    for (int i = 0; i < count; ++i) {
      h[offset + i] = dist(rng);
    }
  };

  fill_kaiming(offset_conv1_w,
               ConvWeightCount(conv1_out_c, image_channels, conv1_k),
               image_channels * conv1_k * conv1_k);
  fill_kaiming(offset_conv2_w,
               ConvWeightCount(conv2_out_c, conv1_out_c, conv2_k),
               conv1_out_c * conv2_k * conv2_k);
  fill_kaiming(offset_conv3_w,
               ConvWeightCount(conv3_out_c, conv2_out_c, conv3_k),
               conv2_out_c * conv3_k * conv3_k);
  fill_kaiming(offset_conv4_w,
               ConvWeightCount(conv4_out_c, conv3_out_c, conv4_k),
               conv3_out_c * conv4_k * conv4_k);
  fill_kaiming(offset_conv5_w,
               ConvWeightCount(conv5_out_c, conv4_out_c, conv5_k),
               conv4_out_c * conv5_k * conv5_k);
  fill_kaiming(offset_linear1_w, flatten_features * linear1_out,
               flatten_features);
  fill_kaiming(offset_linear2_w, linear1_out * linear2_out, linear1_out);
  fill_kaiming(offset_linear3_w, linear2_out * linear3_out, linear2_out);

  for (int i = 0; i < linear1_out; ++i) {
    h[offset_layernorm_gamma + i] = 1.0f;  // LayerNorm.gamma, beta уже 0
  }

  CUDA_CHECK(cudaMemcpy(d_params_, h.data(), num_params * sizeof(float),
                        cudaMemcpyHostToDevice));
}

// Y(n_rows, out) = X(n_rows, in) @ W(out, in)^T + b.
// cuBLAS по умолчанию в column-major, а X/W/Y у нас лежат по строкам
// (row-major) — используем стандартный приём: тот же массив, прочитанный
// как column-major, представляет транспонированную матрицу. Отсюда:
//   cublasSgemm(T, N, out, n_rows, in, W,in, X,in, Y,out)
// (эквивалентно схеме row-major линейного слоя на cuBLAS из matmul_forward
// в llm.c; см. также LinearBackward ниже).
void Model::LinearForward(const float* x, const float* w, const float* b,
                          int n_rows, int in_features, int out_features,
                          float* y) {
  const float alpha = 1.0f, beta = 0.0f;
  CUBLAS_CHECK(cublasSgemm(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, out_features,
                           n_rows, in_features, &alpha, w, in_features, x,
                           in_features, &beta, y, out_features));
  LaunchAddBias(y, b, n_rows, out_features);
}

// dX(n_rows, in) = dY(n_rows, out) @ W(out, in)
// dW(out, in)    = dY(n_rows, out)^T @ X(n_rows, in)
// db(out)        = sum по строкам dY   (LaunchColumnSum, out обнулять не
//                                       нужно — атомики начинают с нуля
//                                       внутри cudaMemset здесь).
void Model::LinearBackward(const float* dy, const float* x, const float* w,
                           int n_rows, int in_features, int out_features,
                           float* dw, float* db, float* dx) {
  const float alpha = 1.0f, beta = 0.0f;
  CUBLAS_CHECK(cublasSgemm(cublas_, CUBLAS_OP_N, CUBLAS_OP_N, in_features,
                           n_rows, out_features, &alpha, w, in_features, dy,
                           out_features, &beta, dx, in_features));
  CUBLAS_CHECK(cublasSgemm(cublas_, CUBLAS_OP_N, CUBLAS_OP_T, in_features,
                           out_features, n_rows, &alpha, x, in_features, dy,
                           out_features, &beta, dw, in_features));
  CUDA_CHECK(cudaMemset(db, 0, out_features * sizeof(float)));
  LaunchColumnSum(dy, n_rows, out_features, db);
}

const float* Model::Forward(const float* d_images, int n_rows) {
  const float* c1 =
      conv1_.Forward(d_images, n_rows, workspace_, workspace_bytes_);
  const float* c2 = conv2_.Forward(c1, n_rows, workspace_, workspace_bytes_);
  const float* c3 = conv3_.Forward(c2, n_rows, workspace_, workspace_bytes_);
  const float* c4 = conv4_.Forward(c3, n_rows, workspace_, workspace_bytes_);
  const float* c5 = conv5_.Forward(c4, n_rows, workspace_, workspace_bytes_);
  // c5 — (n_rows, 256, 4, 4), в памяти побайтово совпадает с (n_rows, 4096):
  // flatten ничего не делает руками. Запоминаем указатель — понадобится в
  // Backward для LinearBackward(..., x=last_flatten_, ...).
  last_flatten_ = c5;

  LinearForward(c5, d_params_ + offset_linear1_w, d_params_ + offset_linear1_b,
                n_rows, flatten_features, linear1_out, linear1_out_);
  LaunchLayerNormForward(linear1_out_, d_params_ + offset_layernorm_gamma,
                         d_params_ + offset_layernorm_beta, layernorm_out_,
                         mean_cache_, rstd_cache_, n_rows, linear1_out,
                         layernorm_eps);
  LaunchReluForward(layernorm_out_, relu1_out_, n_rows * linear1_out);
  LinearForward(relu1_out_, d_params_ + offset_linear2_w,
                d_params_ + offset_linear2_b, n_rows, linear1_out, linear2_out,
                linear2_out_);
  LaunchReluForward(linear2_out_, relu2_out_, n_rows * linear2_out);
  LinearForward(relu2_out_, d_params_ + offset_linear3_w,
                d_params_ + offset_linear3_b, n_rows, linear2_out, linear3_out,
                logits_);
  return logits_;
}

float Model::ComputeLoss(const int* d_labels, int n_rows) {
  last_labels_ = d_labels;
  LaunchSoftmaxForward(logits_, d_labels, probs_, per_sample_loss_, n_rows,
                       num_classes);
  std::vector<float> h_loss(n_rows);
  CUDA_CHECK(cudaMemcpy(h_loss.data(), per_sample_loss_, n_rows * sizeof(float),
                        cudaMemcpyDeviceToHost));
  float total = 0.0f;
  for (float v : h_loss) total += v;
  return total / static_cast<float>(n_rows);
}

void Model::Backward(int n_rows) {
  LaunchSoftmaxCeBackward(probs_, last_labels_, d_logits_, n_rows, num_classes);

  LinearBackward(d_logits_, relu2_out_, d_params_ + offset_linear3_w, n_rows,
                 linear2_out, linear3_out, d_grads_ + offset_linear3_w,
                 d_grads_ + offset_linear3_b, d_relu2_out_);
  LaunchReluBackward(d_relu2_out_, relu2_out_, d_linear2_out_,
                     n_rows * linear2_out);

  LinearBackward(d_linear2_out_, relu1_out_, d_params_ + offset_linear2_w,
                 n_rows, linear1_out, linear2_out, d_grads_ + offset_linear2_w,
                 d_grads_ + offset_linear2_b, d_relu1_out_);
  LaunchReluBackward(d_relu1_out_, relu1_out_, d_layernorm_out_,
                     n_rows * linear1_out);

  LaunchLayerNormBackwardInput(
      d_layernorm_out_, linear1_out_, d_params_ + offset_layernorm_gamma,
      mean_cache_, rstd_cache_, d_linear1_out_, n_rows, linear1_out);
  LaunchLayerNormBackwardParams(d_layernorm_out_, linear1_out_, mean_cache_,
                                rstd_cache_, d_grads_ + offset_layernorm_gamma,
                                d_grads_ + offset_layernorm_beta, n_rows,
                                linear1_out);

  LinearBackward(d_linear1_out_, last_flatten_, d_params_ + offset_linear1_w,
                 n_rows, flatten_features, linear1_out,
                 d_grads_ + offset_linear1_w, d_grads_ + offset_linear1_b,
                 d_flatten_);

  const float* d_c4 =
      conv5_.Backward(d_flatten_, n_rows, workspace_, workspace_bytes_);
  const float* d_c3 =
      conv4_.Backward(d_c4, n_rows, workspace_, workspace_bytes_);
  const float* d_c2 =
      conv3_.Backward(d_c3, n_rows, workspace_, workspace_bytes_);
  const float* d_c1 =
      conv2_.Backward(d_c2, n_rows, workspace_, workspace_bytes_);
  conv1_.Backward(d_c1, n_rows, workspace_,
                  workspace_bytes_);  // градиент по
                                      // изображениям не нужен
}

void Model::SgdStep(float lr) {
  LaunchSgdUpdate(d_params_, d_grads_, d_velocity_, num_params, lr, momentum);
}

void Model::Predict(int* d_predictions, int n_rows) const {
  LaunchArgmax(logits_, d_predictions, n_rows, num_classes);
}

// Простой бинарный формат: 4 байта num_params (проверка, что чекпоинт от
// той же архитектуры), затем num_params чисел float32 подряд, в порядке
// смещений из common.h. Ни оптимизатор (d_velocity_), ни датасет сюда не
// попадают — только d_params_, как и требует задание.
void Model::CopyGradsToHost(float* host_grads) const {
  CUDA_CHECK(cudaMemcpy(host_grads, d_grads_, num_params * sizeof(float),
                        cudaMemcpyDeviceToHost));
}

bool Model::SaveCheckpoint(const char* path) const {
  std::vector<float> h_params(num_params);
  CUDA_CHECK(cudaMemcpy(h_params.data(), d_params_, num_params * sizeof(float),
                        cudaMemcpyDeviceToHost));

  std::FILE* f = std::fopen(path, "wb");
  if (f == nullptr) {
    return false;
  }
  int32_t stored_num_params = num_params;
  bool ok =
      std::fwrite(&stored_num_params, sizeof(stored_num_params), 1, f) == 1 &&
      std::fwrite(h_params.data(), sizeof(float), num_params, f) ==
          static_cast<std::size_t>(num_params);
  std::fclose(f);
  return ok;
}

bool Model::LoadCheckpoint(const char* path) {
  std::FILE* f = std::fopen(path, "rb");
  if (f == nullptr) {
    return false;
  }
  int32_t stored_num_params = 0;
  if (std::fread(&stored_num_params, sizeof(stored_num_params), 1, f) != 1 ||
      stored_num_params != num_params) {
    std::fclose(f);
    return false;
  }
  std::vector<float> h_params(num_params);
  bool ok = std::fread(h_params.data(), sizeof(float), num_params, f) ==
            static_cast<std::size_t>(num_params);
  std::fclose(f);
  if (!ok) {
    return false;
  }
  CUDA_CHECK(cudaMemcpy(d_params_, h_params.data(), num_params * sizeof(float),
                        cudaMemcpyHostToDevice));
  return true;
}