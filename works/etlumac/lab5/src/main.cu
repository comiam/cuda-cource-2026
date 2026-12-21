// CLI, тренировочный и eval-циклы — всё в одном файле, как в main.cu Lab 4:
// парсинг аргументов, проверки путей и сами циклы — это одна история про
// "как запустить модель", и читать её удобнее подряд, а не по трём файлам.

#include <sys/stat.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "cifar100_data.h"
#include "common.h"
#include "kernels.h"
#include "model.h"

namespace {

// --- простой RAII для одного cudaMalloc/cudaFree, только для локальных
// буферов main.cu (в духе DeviceArray из Lab 4) ---
class DeviceArray {
 public:
  DeviceArray() = default;
  explicit DeviceArray(std::size_t count) { Allocate(count); }
  ~DeviceArray() { cudaFree(ptr_); }
  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;

  void Allocate(std::size_t count) {
    cudaFree(ptr_);
    CUDA_CHECK(cudaMalloc(&ptr_, count * sizeof(float)));
  }

  float* get() const { return ptr_; }

 private:
  float* ptr_ = nullptr;
};

class DeviceIntArray {
 public:
  explicit DeviceIntArray(std::size_t count) {
    CUDA_CHECK(cudaMalloc(&ptr_, count * sizeof(int)));
  }
  ~DeviceIntArray() { cudaFree(ptr_); }
  DeviceIntArray(const DeviceIntArray&) = delete;
  DeviceIntArray& operator=(const DeviceIntArray&) = delete;

  int* get() const { return ptr_; }

 private:
  int* ptr_ = nullptr;
};

class DeviceByteArray {
 public:
  explicit DeviceByteArray(std::size_t count) {
    CUDA_CHECK(cudaMalloc(&ptr_, count));
  }
  ~DeviceByteArray() { cudaFree(ptr_); }
  DeviceByteArray(const DeviceByteArray&) = delete;
  DeviceByteArray& operator=(const DeviceByteArray&) = delete;

  unsigned char* get() const { return ptr_; }

 private:
  unsigned char* ptr_ = nullptr;
};

// --- аргументы командной строки ---

struct Args {
  std::string mode = "eval";
  std::string input;
  std::string output;
};

void PrintHelp() {
  std::printf(
      "Лабораторная 5: AlexNet-style CNN на CIFAR-100\n\n"
      "Использование:\n"
      "  submission --mode train --input <train.bin> --output <model.ckpt>\n"
      "  submission [--mode eval] --input <test.bin> --output "
      "<predictions.txt>\n"
      "  submission --help\n\n"
      "Аргументы:\n"
      "  --mode    train или eval (по умолчанию eval)\n"
      "  --input   путь к бинарному файлу CIFAR-100\n"
      "  --output  train: путь к файлу чекпоинта (например, model.ckpt);\n"
      "            eval: путь к файлу предсказаний (например,\n"
      "            predictions.txt) — по одному классу 0-99 на строку\n"
      "  --help    показать эту справку и выйти с кодом 0\n\n"
      "В режиме eval чекпоинт model.ckpt читается из каталога, где лежит\n"
      "--input. --output не должен совпадать ни с --input, ни с чекпоинтом,\n"
      "в том числе через символическую ссылку.\n");
}

// Разбор аргументов в духе ParseArgs/ReadValue из Lab 4: по одному argv за
// раз, у каждого флага, принимающего значение, есть следующий argv.
bool ParseArgs(int argc, char** argv, Args* args) {
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    auto NextValue = [&](const char* flag) -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "Флагу %s не хватает значения\n", flag);
        return nullptr;
      }
      return argv[++i];
    };

    if (arg == "--mode") {
      const char* v = NextValue("--mode");
      if (v == nullptr) return false;
      args->mode = v;
    } else if (arg == "--input") {
      const char* v = NextValue("--input");
      if (v == nullptr) return false;
      args->input = v;
    } else if (arg == "--output") {
      const char* v = NextValue("--output");
      if (v == nullptr) return false;
      args->output = v;
    } else {
      std::fprintf(stderr, "Неизвестный аргумент: %s\n", arg.c_str());
      return false;
    }
  }
  return true;
}

// --- пути: каталог файла и проверка "это один и тот же файл?" ---
//
// Специально не используем std::filesystem — для нужных здесь проверок
// хватает POSIX stat/lstat, а работа с device/inode напрямую к тому же
// надёжнее ловит скрытое совпадение путей через символическую ссылку, чем
// сравнение лексических строк.

std::string DirName(const std::string& path) {
  std::size_t pos = path.find_last_of('/');
  if (pos == std::string::npos) return ".";
  if (pos == 0) return "/";
  return path.substr(0, pos);
}

bool PathExists(const std::string& path) {
  struct stat st;
  return stat(path.c_str(), &st) == 0;
}

// true, если a и b — существующие пути на один и тот же файл (по
// device+inode) или текстуально совпадают (на случай, когда файл выхода
// ещё не создан и stat() по нему не отработает).
bool SamePath(const std::string& a, const std::string& b) {
  if (a == b) return true;
  struct stat sa, sb;
  if (stat(a.c_str(), &sa) != 0 || stat(b.c_str(), &sb) != 0) return false;
  return sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino;
}

constexpr const char* kCheckpointName = "model.ckpt";

// Пробное открытие пути на запись (fail fast, до дорогих вычислений) — сразу
// закрываем, реальная запись происходит позже штатным кодом (SaveCheckpoint
// или fopen в EvaluateDataset).
bool CanOpenForWrite(const std::string& path) {
  std::FILE* probe = std::fopen(path.c_str(), "wb");
  if (probe == nullptr) return false;
  std::fclose(probe);
  return true;
}

// --- тренировка ---

// Прогоняет все эпохи обучения (shuffle, forward/backward/SGD-шаг по
// батчам, step-decay learning rate) и печатает loss по эпохам.
void TrainEpochs(Model* model, Cifar100Data* data) {
  DeviceArray d_images(static_cast<std::size_t>(max_batch_size) *
                       image_channels * image_size * image_size);
  DeviceIntArray d_labels(max_batch_size);
  DeviceByteArray d_scratch_pixels(static_cast<std::size_t>(max_batch_size) *
                                   cifar_pixel_bytes);

  float lr = default_lr;
  for (int epoch = 0; epoch < default_epochs; ++epoch) {
    ShuffleEpoch(data, default_seed + static_cast<unsigned>(epoch));
    if (epoch > 0 && epoch % lr_decay_every_epochs == 0) {
      lr /= lr_decay_factor;
    }

    double epoch_loss = 0.0;
    int num_batches = 0;
    for (int begin = 0; begin < data->num_records; begin += max_batch_size) {
      int count = std::min(max_batch_size, data->num_records - begin);
      CopyBatchToDevice(*data, begin, count, d_images.get(), d_labels.get(),
                        /*d_original_indices=*/nullptr, d_scratch_pixels.get());

      model->Forward(d_images.get(), count);
      float loss = model->ComputeLoss(d_labels.get(), count);
      model->Backward(count);
      model->SgdStep(lr);

      epoch_loss += loss;
      ++num_batches;
    }

    std::printf("Эпоха %d/%d: loss=%.4f, lr=%.5f\n", epoch + 1, default_epochs,
                epoch_loss / num_batches, lr);
  }
}

int RunTrain(const Args& args) {
  Cifar100Data data;
  if (!LoadCifar100(args.input, &data)) {
    std::fprintf(stderr, "Не удалось прочитать CIFAR-100 из %s\n",
                 args.input.c_str());
    return 2;
  }

  // --output в train — это путь к самому файлу чекпоинта (как в примерах
  // CLI в README: `--output model.ckpt`), а не каталог: каталог, в котором
  // он лежит, должен существовать заранее, мы его не создаём. Проверяем
  // возможность записи СРАЗУ (fail fast), а не только после полного
  // обучения — иначе на неверном --output тратим все эпохи впустую перед
  // тем, как вернуть ошибку.
  if (!CanOpenForWrite(args.output)) {
    std::fprintf(stderr, "Не удалось открыть %s на запись\n",
                 args.output.c_str());
    return 1;
  }

  Model model(max_batch_size);
  model.InitRandom(default_seed);
  TrainEpochs(&model, &data);

  if (!model.SaveCheckpoint(args.output.c_str())) {
    std::fprintf(stderr, "Не удалось сохранить чекпоинт в %s\n",
                 args.output.c_str());
    return 1;  // не входные данные, а невозможность записать результат
  }
  std::printf("Чекпоинт сохранён: %s\n", args.output.c_str());
  return 0;
}

// --- оценка ---

// Прогоняет весь датасет через модель по батчам: пишет predictions.txt (по
// одному предсказанному классу на строку, в порядке входа) и параллельно
// раскладывает предсказания/метки по исходному индексу записи в
// all_predictions/all_labels (нужно errors.txt ниже). correct/mean_loss —
// результат для печати в RunEval. false — не удалось открыть predictions.txt.
bool EvaluateDataset(Model* model, const Cifar100Data& data,
                     const std::string& predictions_path,
                     std::vector<int>* all_predictions,
                     std::vector<int>* all_labels, int* out_correct,
                     double* out_mean_loss) {
  DeviceArray d_images(static_cast<std::size_t>(max_batch_size) *
                       image_channels * image_size * image_size);
  DeviceIntArray d_labels(max_batch_size);
  DeviceIntArray d_predictions(max_batch_size);
  DeviceIntArray d_original_indices(max_batch_size);
  DeviceByteArray d_scratch_pixels(static_cast<std::size_t>(max_batch_size) *
                                   cifar_pixel_bytes);

  std::FILE* predictions_file = std::fopen(predictions_path.c_str(), "w");
  if (predictions_file == nullptr) {
    std::fprintf(stderr, "Не удалось открыть %s на запись\n",
                 predictions_path.c_str());
    return false;
  }

  int correct = 0;
  double loss_sum = 0.0;  // средневзвешено по размеру батча, для неполного
                          // последнего батча — см. печать в RunEval
  for (int begin = 0; begin < data.num_records; begin += max_batch_size) {
    int count = std::min(max_batch_size, data.num_records - begin);
    CopyBatchToDevice(data, begin, count, d_images.get(), d_labels.get(),
                      d_original_indices.get(), d_scratch_pixels.get());

    model->Forward(d_images.get(), count);
    // ComputeLoss должен идти сразу после Forward (см. model.h) — здесь он
    // нужен только для отчёта (loss на eval-выборке — см. README
    // "Результаты"), сами веса не меняются: Backward/SgdStep не вызываются.
    loss_sum +=
        static_cast<double>(model->ComputeLoss(d_labels.get(), count)) * count;
    model->Predict(d_predictions.get(), count);

    std::vector<int> h_pred(count), h_labels(count), h_orig(count);
    CUDA_CHECK(cudaMemcpy(h_pred.data(), d_predictions.get(),
                          count * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_labels.data(), d_labels.get(), count * sizeof(int),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_orig.data(), d_original_indices.get(),
                          count * sizeof(int), cudaMemcpyDeviceToHost));

    for (int i = 0; i < count; ++i) {
      int record = h_orig[i];
      (*all_predictions)[record] = h_pred[i];
      (*all_labels)[record] = h_labels[i];
      if (h_pred[i] == h_labels[i]) ++correct;
      std::fprintf(predictions_file, "%d\n", h_pred[i]);
    }
  }
  std::fclose(predictions_file);

  *out_correct = correct;
  *out_mean_loss = loss_sum / data.num_records;
  return true;
}

// Строит errors.txt полностью на GPU через CollectErrorIndices (Scan +
// scatter, без атомиков и без расчёта смещений на CPU). all_predictions/
// all_labels уже упорядочены по исходному индексу записи (см.
// EvaluateDataset). false — не удалось открыть errors.txt на запись.
bool WriteErrorsFile(const std::vector<int>& all_predictions,
                     const std::vector<int>& all_labels,
                     const std::string& errors_path, int* out_num_errors) {
  int n = static_cast<int>(all_predictions.size());
  DeviceIntArray d_all_predictions(n);
  DeviceIntArray d_all_labels(n);
  DeviceIntArray d_all_original_indices(n);
  DeviceIntArray d_error_indices(n);

  CUDA_CHECK(cudaMemcpy(d_all_predictions.get(), all_predictions.data(),
                        n * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_all_labels.get(), all_labels.data(), n * sizeof(int),
                        cudaMemcpyHostToDevice));
  std::vector<int> identity(n);
  for (int i = 0; i < n; ++i) identity[i] = i;
  CUDA_CHECK(cudaMemcpy(d_all_original_indices.get(), identity.data(),
                        n * sizeof(int), cudaMemcpyHostToDevice));

  int num_errors = CollectErrorIndices(
      d_all_predictions.get(), d_all_labels.get(), d_all_original_indices.get(),
      n, d_error_indices.get());

  std::vector<int> h_error_indices(num_errors);
  if (num_errors > 0) {
    CUDA_CHECK(cudaMemcpy(h_error_indices.data(), d_error_indices.get(),
                          num_errors * sizeof(int), cudaMemcpyDeviceToHost));
  }

  std::FILE* errors_file = std::fopen(errors_path.c_str(), "w");
  if (errors_file == nullptr) {
    std::fprintf(stderr, "Не удалось открыть %s на запись\n",
                 errors_path.c_str());
    return false;
  }
  for (int idx : h_error_indices) {
    std::fprintf(errors_file, "%d\n", idx);
  }
  std::fclose(errors_file);

  *out_num_errors = num_errors;
  return true;
}

int RunEval(const Args& args) {
  std::string ckpt_path = DirName(args.input) + "/" + kCheckpointName;
  // Конфликт с весами — ошибка выполнения (1), проверяем до чтения входа
  // и до открытия --output на запись.
  if (SamePath(args.output, ckpt_path)) {
    std::fprintf(stderr, "--output не должен совпадать с чекпоинтом (%s)\n",
                 ckpt_path.c_str());
    return 1;
  }

  Cifar100Data data;
  if (!LoadCifar100(args.input, &data)) {
    std::fprintf(stderr, "Не удалось прочитать CIFAR-100 из %s\n",
                 args.input.c_str());
    return 2;
  }

  if (!PathExists(ckpt_path)) {
    std::fprintf(stderr, "Чекпоинт не найден рядом с --input: %s\n",
                 ckpt_path.c_str());
    return 2;
  }

  // --output в eval — путь к самому файлу предсказаний (как в примерах CLI
  // в README: `--output predictions.txt`), а не каталог. errors.txt — наш
  // дополнительный диагностический файл, не часть CLI-контракта; кладём его
  // рядом, в тот же каталог, что и файл предсказаний.
  Model model(max_batch_size);
  if (!model.LoadCheckpoint(ckpt_path.c_str())) {
    std::fprintf(stderr, "Не удалось загрузить чекпоинт %s\n",
                 ckpt_path.c_str());
    return 2;
  }

  std::vector<int> all_predictions(data.num_records);
  std::vector<int> all_labels(data.num_records);
  int correct = 0;
  double mean_loss = 0.0;
  if (!EvaluateDataset(&model, data, args.output, &all_predictions, &all_labels,
                       &correct, &mean_loss)) {
    return 1;  // не входные данные, а невозможность записать результат
  }

  float accuracy = static_cast<float>(correct) / data.num_records;
  std::printf("Точность: %.4f (%d/%d)\n", accuracy, correct, data.num_records);
  std::printf("Loss (среднее по всем %d примерам): %.4f\n", data.num_records,
              mean_loss);

  // errors.txt — диагностика сверх контракта: её сбой (или совпадение пути
  // со входом/чекпоинтом) не должен ронять основной результат eval.
  std::string errors_path = DirName(args.output) + "/errors.txt";
  if (SamePath(errors_path, args.input) || SamePath(errors_path, ckpt_path) ||
      SamePath(errors_path, args.output)) {
    return 0;
  }
  int num_errors = 0;
  if (!WriteErrorsFile(all_predictions, all_labels, errors_path, &num_errors)) {
    std::fprintf(stderr, "Предупреждение: errors.txt не записан\n");
    return 0;
  }
  std::printf("Ошибок: %d, записаны в %s\n", num_errors, errors_path.c_str());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  // --help обрабатываем первым и независимо от остальных аргументов:
  // "submission --help" должен вернуть 0, даже если рядом стоит что-то лишнее.
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--help") == 0 ||
        std::strcmp(argv[i], "-h") == 0) {
      PrintHelp();
      return 0;
    }
  }

  Args args;
  if (!ParseArgs(argc, argv, &args)) {
    return 2;
  }
  if (args.mode != "train" && args.mode != "eval") {
    std::fprintf(stderr, "--mode должен быть train или eval, получено: %s\n",
                 args.mode.c_str());
    return 2;
  }
  if (args.input.empty() || args.output.empty()) {
    std::fprintf(stderr, "--input и --output обязательны\n");
    return 2;
  }

  // Несуществующий вход — ошибка входных данных (2), а не конфликт путей.
  if (!PathExists(args.input)) {
    std::fprintf(stderr, "Входной файл не найден: %s\n", args.input.c_str());
    return 2;
  }

  // Конфликт путей проверяем до любой записи в --output (контракт требует
  // вернуть 1, не открывая выход на запись).
  if (SamePath(args.input, args.output)) {
    std::fprintf(stderr, "--output не должен совпадать с --input\n");
    return 1;
  }

  if (args.mode == "train") {
    return RunTrain(args);
  }
  return RunEval(args);
}
