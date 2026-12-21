// verify_vs_pytorch — готовит данные для сверки нашей сети с библиотечным
// (PyTorch) эталоном той же архитектуры. Это отдельное требование задания
// ("Как проверить модель": "Сравните градиенты собственных операций с
// библиотечным эталоном... Проверьте также выбранные параметры всей сети"),
// отличное от проверки отдельных ядер в tests/ (там сверка с собственным
// CPU-эталоном и конечными разностями).
//
// Берёт небольшой реальный батч CIFAR-100, веса из уже обученного чекпоинта,
// прогоняет Forward -> ComputeLoss -> Backward и сохраняет в out_dir:
//   batch.bin  — n_rows, затем n_rows меток (int32), затем нормализованные
//                входные изображения (n_rows*3*32*32 float32, NCHW) — чтобы
//                Python читал ровно те же числа, что видела сеть, а не
//                пересчитывал нормализацию сам и не ловил расхождения в
//                последнем бите;
//   logits.bin — n_rows, num_classes, затем n_rows*num_classes float32;
//   grads.bin  — num_params, затем num_params float32 (порядок смещений —
//                как в common.h);
//   loss.txt   — средний по батчу loss одним числом.
//
// Использование:
//   ./build/verify_vs_pytorch <train_или_test.bin> <model.ckpt> <out_dir>
//   [n_rows=8]
//
// out_dir должен существовать (mkdir -p перед запуском).

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "cifar100_data.h"
#include "common.h"
#include "model.h"

namespace {

bool WriteInt32(std::FILE* f, int32_t v) {
  return std::fwrite(&v, sizeof(v), 1, f) == 1;
}

bool WriteFloats(std::FILE* f, const float* data, std::size_t count) {
  return std::fwrite(data, sizeof(float), count, f) == count;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(
        stderr,
        "Использование: %s <данные.bin> <model.ckpt> <out_dir> [n_rows=8]\n",
        argv[0]);
    return 1;
  }
  std::string data_path = argv[1];
  std::string ckpt_path = argv[2];
  std::string out_dir = argv[3];
  int n_rows = argc > 4 ? std::atoi(argv[4]) : 8;

  Cifar100Data data;
  if (!LoadCifar100(data_path, &data)) {
    std::fprintf(stderr, "Не удалось прочитать %s\n", data_path.c_str());
    return 2;
  }
  if (n_rows <= 0 || n_rows > data.num_records) n_rows = data.num_records;
  UseIdentityOrder(&data);  // без перемешивания, порядок как в файле

  Model model(n_rows);
  if (!model.LoadCheckpoint(ckpt_path.c_str())) {
    std::fprintf(stderr, "Не удалось загрузить чекпоинт %s\n",
                 ckpt_path.c_str());
    return 2;
  }

  const std::size_t pixels_per_image =
      static_cast<std::size_t>(image_channels) * image_size * image_size;

  float* d_images = nullptr;
  int* d_labels = nullptr;
  unsigned char* d_scratch = nullptr;
  CUDA_CHECK(cudaMalloc(&d_images, static_cast<std::size_t>(n_rows) *
                                       pixels_per_image * sizeof(float)));
  CUDA_CHECK(
      cudaMalloc(&d_labels, static_cast<std::size_t>(n_rows) * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_scratch,
                        static_cast<std::size_t>(n_rows) * cifar_pixel_bytes));

  CopyBatchToDevice(data, /*begin=*/0, n_rows, d_images, d_labels,
                    /*d_original_indices=*/nullptr, d_scratch);

  const float* logits = model.Forward(d_images, n_rows);
  float loss = model.ComputeLoss(d_labels, n_rows);
  model.Backward(n_rows);

  std::vector<float> h_images(static_cast<std::size_t>(n_rows) *
                              pixels_per_image);
  CUDA_CHECK(cudaMemcpy(h_images.data(), d_images,
                        h_images.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));
  std::vector<int> h_labels(n_rows);
  CUDA_CHECK(cudaMemcpy(h_labels.data(), d_labels, n_rows * sizeof(int),
                        cudaMemcpyDeviceToHost));
  std::vector<float> h_logits(static_cast<std::size_t>(n_rows) * num_classes);
  CUDA_CHECK(cudaMemcpy(h_logits.data(), logits,
                        h_logits.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));
  std::vector<float> h_grads(num_params);
  model.CopyGradsToHost(h_grads.data());

  std::string batch_path = out_dir + "/batch.bin";
  std::string logits_path = out_dir + "/logits.bin";
  std::string grads_path = out_dir + "/grads.bin";
  std::string loss_path = out_dir + "/loss.txt";

  std::FILE* fb = std::fopen(batch_path.c_str(), "wb");
  std::FILE* fl = std::fopen(logits_path.c_str(), "wb");
  std::FILE* fg = std::fopen(grads_path.c_str(), "wb");
  std::FILE* floss = std::fopen(loss_path.c_str(), "w");
  if (fb == nullptr || fl == nullptr || fg == nullptr || floss == nullptr) {
    std::fprintf(
        stderr,
        "Не удалось открыть файлы в %s на запись (каталог существует?)\n",
        out_dir.c_str());
    return 2;
  }

  bool ok = WriteInt32(fb, n_rows);
  for (int i = 0; i < n_rows && ok; ++i) ok = WriteInt32(fb, h_labels[i]);
  ok = ok && WriteFloats(fb, h_images.data(), h_images.size());

  ok = ok && WriteInt32(fl, n_rows) && WriteInt32(fl, num_classes) &&
       WriteFloats(fl, h_logits.data(), h_logits.size());

  ok = ok && WriteInt32(fg, num_params) &&
       WriteFloats(fg, h_grads.data(), h_grads.size());

  std::fprintf(floss, "%.8f\n", loss);

  std::fclose(fb);
  std::fclose(fl);
  std::fclose(fg);
  std::fclose(floss);

  if (!ok) {
    std::fprintf(stderr, "Ошибка записи файлов в %s\n", out_dir.c_str());
    return 2;
  }

  std::printf("OK: n_rows=%d, loss(среднее по батчу)=%.6f\n", n_rows, loss);
  std::printf("Записано: %s, %s, %s, %s\n", batch_path.c_str(),
              logits_path.c_str(), grads_path.c_str(), loss_path.c_str());

  cudaFree(d_images);
  cudaFree(d_labels);
  cudaFree(d_scratch);
  return 0;
}