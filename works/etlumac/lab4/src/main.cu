// Lab 4: cuDNN Perceptron — консольная программа.
//
// Как устроен main.cu: только разбор аргументов, чтение/запись файлов и
// организация mini-batch SGD цикла. Вся арифметика сети — в mlp.h/mlp.cu и
// kernels.h/kernels.cu.
//
// Режимы (см. SUBMISSION_CONTRACT.md и lab4.md):
//   --mode train --input train.txt --output model.ckpt
//       train.txt: пары "x y" по одной на строку. Обучает сеть с нуля на
//       переданных y (для отладки y может отличаться от sin(x)).
//       Сохраняет веса в --output (путь к файлу чекпоинта на выбор
//       пользователя).
//   --mode eval --input test.txt --output predictions.txt   (или без --mode)
//       test.txt: по одному x на строку. Загружает чекпоинт "model.ckpt"
//       из каталога, где лежит --input (не из --output!). Пишет в --output
//       по одному числу на строку, в порядке входа, без заголовка.
//
// Коды возврата: 0 — успех, 2 — неверные аргументы или входные данные
// (включая нечитаемый вход и отсутствующий/пустой чекпоинт), 1 — ошибка
// выполнения или записи результата.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "common.h"
#include "mlp.h"

namespace {

constexpr int default_epochs = 2000;
constexpr float default_lr = 0.05f;
constexpr int default_batch_size = 64;
constexpr unsigned default_seed = 42;
constexpr int eval_chunk_size = 4096;
constexpr const char* checkpoint_name = "model.ckpt";

void PrintHelp() {
  std::printf(
      "Lab 4: cuDNN Perceptron — обучение и применение MLP 1->16->1 для "
      "sin(x)\n\n"
      "Использование:\n"
      "  ./submission --mode train --input <файл> --output <файл> "
      "[опции]\n"
      "  ./submission [--mode eval] --input <файл> --output <файл> "
      "[опции]\n\n"
      "Режимы:\n"
      "  train   Читает из --input пары \"x y\" (по одной на строку),\n"
      "          обучает сеть с нуля и сохраняет веса в файл --output.\n"
      "  eval    Режим по умолчанию. Читает из --input по одному x на\n"
      "          строку, загружает чекпоинт \"%s\" из каталога файла\n"
      "          --input и пишет в --output по одному числу на строку, в\n"
      "          порядке входа, без заголовка. Обучающие данные не нужны;\n"
      "          веса не меняются.\n\n"
      "Общие аргументы:\n"
      "  --input <файл>    Путь к входному файлу. Обязателен.\n"
      "  --output <файл>   Путь к выходному файлу. Обязателен.\n"
      "  --mode <режим>    train или eval. По умолчанию eval.\n"
      "  --help            Показать эту справку и выйти с кодом 0.\n\n"
      "Аргументы режима train (необязательные, со значениями по "
      "умолчанию):\n"
      "  --epochs <N>       Число эпох обучения. По умолчанию %d.\n"
      "  --lr <F>           Скорость обучения (learning rate). По "
      "умолчанию %.3f.\n"
      "  --batch-size <N>   Размер мини-батча. По умолчанию %d.\n"
      "  --seed <N>         Seed для инициализации весов и "
      "перемешивания. По умолчанию %u.\n\n"
      "Форматы файлов:\n"
      "  train.txt (вход train):   \"<x> <y>\\n\" на строку, оба числа "
      "float.\n"
      "  test.txt  (вход eval):    \"<x>\\n\" на строку.\n"
      "  predictions.txt (выход eval): \"<y_hat>\\n\" на строку, без "
      "заголовка.\n"
      "  model.ckpt (выход train, вход eval): свой текстовый формат, "
      "см. README.\n\n"
      "Коды возврата: 0 успех, 2 неверные аргументы/входные данные "
      "(включая\n"
      "отсутствующий или пустой чекпоинт), 1 ошибка выполнения или "
      "записи.\n",
      checkpoint_name, default_epochs, default_lr, default_batch_size,
      default_seed);
}

struct Args {
  std::string mode = "eval";
  std::string input;
  std::string output;
  int epochs = default_epochs;
  float lr = default_lr;
  int batch_size = default_batch_size;
  unsigned seed = default_seed;
  bool help = false;
};

using NextValueFn = std::function<const char*(const char*)>;

// Забирает значение аргумента name (следующий элемент argv) в *out.
// false — если значения нет (next_value уже напечатала сообщение).
bool ReadValue(const NextValueFn& next_value, const char* name,
               std::string* out) {
  const char* v = next_value(name);
  if (v == nullptr) {
    return false;
  }
  *out = v;
  return true;
}

// Разбирает один из "числовых" аргументов режима train (--epochs/--lr/
// --batch-size/--seed). *matched сообщает вызывающему коду, был ли arg вообще
// одним из них:
//   *matched == false            -- arg не из этой группы, нужно смотреть
//                                    дальше;
//   *matched == true, вернула true  -- значение успешно разобрано;
//   *matched == true, вернула false -- значению неоткуда взяться (ошибка 2).
bool ParseTrainingArg(const std::string& arg, const NextValueFn& next_value,
                      Args* args, bool* matched) {
  *matched = arg == "--epochs" || arg == "--lr" || arg == "--batch-size" ||
             arg == "--seed";
  if (!*matched) {
    return true;
  }
  std::string v;
  if (!ReadValue(next_value, arg.c_str(), &v)) {
    return false;
  }
  if (arg == "--epochs") {
    args->epochs = std::atoi(v.c_str());
  } else if (arg == "--lr") {
    args->lr = static_cast<float>(std::atof(v.c_str()));
  } else if (arg == "--batch-size") {
    args->batch_size = std::atoi(v.c_str());
  } else {
    args->seed = static_cast<unsigned>(std::strtoul(v.c_str(), nullptr, 10));
  }
  return true;
}

// Разбирает один аргумент командной строки (вместе с его значением, если оно
// нужно). false — неизвестный или неполный аргумент (ошибка 2).
bool ParseOneArg(const std::string& arg, const NextValueFn& next_value,
                 Args* args) {
  if (arg == "--help" || arg == "-h") {
    args->help = true;
    return true;
  }
  if (arg == "--mode") {
    return ReadValue(next_value, "--mode", &args->mode);
  }
  if (arg == "--input") {
    return ReadValue(next_value, "--input", &args->input);
  }
  if (arg == "--output") {
    return ReadValue(next_value, "--output", &args->output);
  }

  bool matched = false;
  if (!ParseTrainingArg(arg, next_value, args, &matched)) {
    return false;
  }
  if (!matched) {
    std::fprintf(stderr, "Неизвестный аргумент: %s\n", arg.c_str());
    return false;
  }
  return true;
}

// Возвращает false при неизвестном или неполном аргументе (ошибка 2).
// Сам разбор одного аргумента — в ParseOneArg; здесь только проход по argv и
// выдача следующего элемента argv как значения аргумента.
bool ParseArgs(int argc, char** argv, Args* args) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    NextValueFn next_value = [&](const char* name) -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "Аргументу %s нужно значение\n", name);
        return nullptr;
      }
      return argv[++i];
    };
    if (!ParseOneArg(arg, next_value, args)) {
      return false;
    }
  }
  return true;
}

// Каталог файла по его пути: "a/b/c.txt" -> "a/b", "c.txt" -> ".".
std::string DirName(const std::string& path) {
  std::size_t pos = path.find_last_of('/');
  if (pos == std::string::npos) {
    return ".";
  }
  if (pos == 0) {
    return "/";
  }
  return path.substr(0, pos);
}

// Читает пары "x y" по одной на строку. false — если файл не открылся или
// в нём нет ни одной корректной строки с двумя числами.
bool ReadPairs(const std::string& path, std::vector<float>* xs,
               std::vector<float>* ys) {
  std::ifstream file(path);
  if (!file.is_open()) {
    return false;
  }
  std::string line;
  while (std::getline(file, line)) {
    if (line.find_first_not_of(" \t\r\n") == std::string::npos) {
      continue;  // пустая строка
    }
    std::istringstream iss(line);
    float x = 0.0f;
    float y = 0.0f;
    if (!(iss >> x >> y)) {
      return false;  // битая строка — считаем входные данные неверными
    }
    xs->push_back(x);
    ys->push_back(y);
  }
  return !xs->empty();
}

// Читает по одному x на строку. Аналогично ReadPairs по правилам ошибок.
bool ReadSingles(const std::string& path, std::vector<float>* xs) {
  std::ifstream file(path);
  if (!file.is_open()) {
    return false;
  }
  std::string line;
  while (std::getline(file, line)) {
    if (line.find_first_not_of(" \t\r\n") == std::string::npos) {
      continue;
    }
    std::istringstream iss(line);
    float x = 0.0f;
    if (!(iss >> x)) {
      return false;
    }
    xs->push_back(x);
  }
  return !xs->empty();
}

bool WritePredictions(const std::string& path, const std::vector<float>& ys) {
  std::ofstream file(path);
  if (!file.is_open()) {
    return false;
  }
  file.precision(9);
  for (float y : ys) {
    file << y << "\n";
    if (!file.good()) {
      return false;
    }
  }
  return true;
}

// Детерминированная перестановка индексов [0, n) для перемешивания train
// между эпохами (воспроизводимо благодаря seed).
void ShuffleIndices(std::vector<int>* indices, unsigned seed) {
  std::mt19937 rng(seed);
  for (std::size_t i = indices->size(); i > 1; --i) {
    std::uniform_int_distribution<std::size_t> dist(0, i - 1);
    std::size_t j = dist(rng);
    std::swap((*indices)[i - 1], (*indices)[j]);
  }
}

// RAII-обёртка над cudaMalloc/cudaFree на массив float на device: без неё
// пришлось бы руками звать cudaFree на каждом пути выхода из функции
// (успех, ошибка, ранний return), и легко забыть один из них.
class DeviceArray {
 public:
  explicit DeviceArray(int count) {
    CUDA_CHECK(cudaMalloc(&ptr_, count * sizeof(float)));
  }
  ~DeviceArray() { cudaFree(ptr_); }
  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;

  float* Get() const { return ptr_; }

 private:
  float* ptr_ = nullptr;
};

// Копирует один батч (n_rows строк, начиная с indices[start]) на GPU и
// делает по нему один шаг Forward+Backward+SGD. Вынесено из TrainLoop
// отдельной функцией, чтобы не вкладывать три уровня циклов и вызовы Mlp в
// одну функцию.
void RunBatch(const Args& args, const std::vector<float>& h_x,
              const std::vector<float>& h_y, const std::vector<int>& indices,
              int start, int n_rows, std::vector<float>* h_x_batch,
              std::vector<float>* h_y_batch, Mlp* mlp, float* d_x_batch,
              float* d_y_batch, float* d_y_hat) {
  for (int i = 0; i < n_rows; ++i) {
    int idx = indices[start + i];
    (*h_x_batch)[i] = h_x[idx];
    (*h_y_batch)[i] = h_y[idx];
  }
  CUDA_CHECK(cudaMemcpy(d_x_batch, h_x_batch->data(), n_rows * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_y_batch, h_y_batch->data(), n_rows * sizeof(float),
                        cudaMemcpyHostToDevice));

  mlp->Forward(d_x_batch, n_rows, d_y_hat);
  mlp->Backward(d_x_batch, d_y_hat, d_y_batch, n_rows);
  mlp->SgdStep(args.lr);
}

// Один полный проход mini-batch SGD по всем эпохам: каждую эпоху
// перемешиваем индексы, затем идём батч за батчем (сам батч — см. RunBatch
// выше). Последний батч в эпохе может быть короче batch_size — используем
// фактическое число строк n_rows, память под батч уже выделена на
// max_batch (без cudaMalloc внутри цикла).
void TrainLoop(const Args& args, const std::vector<float>& h_x,
               const std::vector<float>& h_y, int n_total, Mlp* mlp,
               float* d_x_batch, float* d_y_batch, float* d_y_hat) {
  std::vector<int> indices(n_total);
  for (int i = 0; i < n_total; ++i) {
    indices[i] = i;
  }
  int max_batch = args.batch_size <= n_total ? args.batch_size : n_total;
  std::vector<float> h_x_batch(max_batch);
  std::vector<float> h_y_batch(max_batch);

  for (int epoch = 0; epoch < args.epochs; ++epoch) {
    ShuffleIndices(&indices, args.seed + static_cast<unsigned>(epoch));

    for (int start = 0; start < n_total; start += args.batch_size) {
      int n_rows = args.batch_size;
      if (start + n_rows > n_total) {
        n_rows = n_total - start;
      }
      RunBatch(args, h_x, h_y, indices, start, n_rows, &h_x_batch, &h_y_batch,
               mlp, d_x_batch, d_y_batch, d_y_hat);
    }
  }
}

// MSE по всему датасету одним проходом чанками по max_batch строк (веса не
// меняются). Используется для финального train MSE, который печатаем в
// stdout для отчёта.
float ComputeDatasetMse(Mlp* mlp, const float* d_x_all, const float* d_y_all,
                        int n_total, int max_batch, float* d_y_hat) {
  float sum_sq = 0.0f;
  int processed = 0;
  for (int start = 0; start < n_total; start += max_batch) {
    int rows = max_batch;
    if (start + rows > n_total) {
      rows = n_total - start;
    }
    mlp->Forward(d_x_all + start, rows, d_y_hat);
    sum_sq += mlp->SumSquaredError(d_y_hat, d_y_all + start, rows);
    processed += rows;
  }
  return sum_sq / static_cast<float>(processed);
}

// Копирует train-данные целиком на GPU в заранее выделенные буферы.
// Вынесено из RunTrain отдельной функцией вместе с остальными хелперами
// ниже, чтобы не собирать весь разбор режима train в одной функции.
void UploadTrainData(const std::vector<float>& h_x,
                     const std::vector<float>& h_y, int n_total, float* d_x_all,
                     float* d_y_all) {
  CUDA_CHECK(cudaMemcpy(d_x_all, h_x.data(), n_total * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_y_all, h_y.data(), n_total * sizeof(float),
                        cudaMemcpyHostToDevice));
}

int RunTrain(const Args& args) {
  std::vector<float> h_x;
  std::vector<float> h_y;
  if (!ReadPairs(args.input, &h_x, &h_y)) {
    std::fprintf(stderr,
                 "Не удалось прочитать обучающие данные из %s (ожидались "
                 "строки \"x y\")\n",
                 args.input.c_str());
    return 2;
  }
  if (args.batch_size <= 0) {
    std::fprintf(stderr, "--batch-size должен быть положительным\n");
    return 2;
  }

  int n_total = static_cast<int>(h_x.size());
  int max_batch = args.batch_size <= n_total ? args.batch_size : n_total;

  // Буферы на весь датасет и на один батч выделяются один раз и
  // переиспользуются между эпохами/батчами (без cudaMalloc внутри цикла).
  // DeviceArray сама освободит их на любом пути выхода из функции.
  DeviceArray d_x_all(n_total);
  DeviceArray d_y_all(n_total);
  DeviceArray d_x_batch(max_batch);
  DeviceArray d_y_batch(max_batch);
  DeviceArray d_y_hat(max_batch);
  UploadTrainData(h_x, h_y, n_total, d_x_all.Get(), d_y_all.Get());

  Mlp mlp(max_batch);
  mlp.InitRandom(args.seed);

  TrainLoop(args, h_x, h_y, n_total, &mlp, d_x_batch.Get(), d_y_batch.Get(),
            d_y_hat.Get());

  float train_mse = ComputeDatasetMse(&mlp, d_x_all.Get(), d_y_all.Get(),
                                      n_total, max_batch, d_y_hat.Get());
  std::printf("train MSE: %.6f (по %d примерам)\n", train_mse, n_total);

  if (!mlp.SaveCheckpoint(args.output.c_str())) {
    std::fprintf(stderr, "Не удалось записать чекпоинт в %s\n",
                 args.output.c_str());
    return 1;
  }
  return 0;
}

// Прогоняет Forward по всем входным x чанками по max_batch строк и
// складывает предсказания в *h_y_hat. Вынесено из RunEval отдельной
// функцией по той же причине, что и UploadTrainData выше.
void EvalChunks(Mlp* mlp, const std::vector<float>& h_x, int max_batch,
                float* d_x, float* d_y_hat, std::vector<float>* h_y_hat) {
  int n_total = static_cast<int>(h_x.size());
  for (int start = 0; start < n_total; start += max_batch) {
    int n_rows = max_batch;
    if (start + n_rows > n_total) {
      n_rows = n_total - start;
    }
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data() + start, n_rows * sizeof(float),
                          cudaMemcpyHostToDevice));
    mlp->Forward(d_x, n_rows, d_y_hat);
    CUDA_CHECK(cudaMemcpy(h_y_hat->data() + start, d_y_hat,
                          n_rows * sizeof(float), cudaMemcpyDeviceToHost));
  }
}

int RunEval(const Args& args) {
  std::vector<float> h_x;
  if (!ReadSingles(args.input, &h_x)) {
    std::fprintf(
        stderr,
        "Не удалось прочитать входные данные из %s (ожидался один x на "
        "строку)\n",
        args.input.c_str());
    return 2;
  }

  std::string ckpt_path = DirName(args.input) + "/" + checkpoint_name;
  int n_total = static_cast<int>(h_x.size());
  int max_batch = n_total <= eval_chunk_size ? n_total : eval_chunk_size;
  Mlp mlp(max_batch);

  if (!mlp.LoadCheckpoint(ckpt_path.c_str())) {
    std::fprintf(stderr,
                 "Отсутствующий или пустой чекпоинт: %s (искали рядом с "
                 "--input)\n",
                 ckpt_path.c_str());
    return 2;
  }

  DeviceArray d_x(max_batch);
  DeviceArray d_y_hat(max_batch);
  std::vector<float> h_y_hat(n_total);
  EvalChunks(&mlp, h_x, max_batch, d_x.Get(), d_y_hat.Get(), &h_y_hat);

  if (!WritePredictions(args.output, h_y_hat)) {
    std::fprintf(stderr, "Не удалось записать предсказания в %s\n",
                 args.output.c_str());
    return 1;
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Args args;
  if (!ParseArgs(argc, argv, &args)) {
    return 2;
  }
  if (args.help) {
    PrintHelp();
    return 0;
  }
  if (args.input.empty() || args.output.empty()) {
    std::fprintf(stderr, "Нужны оба аргумента: --input и --output\n");
    return 2;
  }
  if (args.mode != "train" && args.mode != "eval") {
    std::fprintf(stderr, "--mode должен быть train или eval\n");
    return 2;
  }

  if (args.mode == "train") {
    return RunTrain(args);
  }
  return RunEval(args);
}
