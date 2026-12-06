#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "image.h"
#include "kernels.h"

struct Args {
  std::string input;
  std::string output;
  std::string mode = "global";
  int block_x = 16;
  int block_y = 16;
  int repeats = 100;
  bool synthetic = false;
  bool bench = false;
  int width = 0;
  int height = 0;
};

struct Timings {
  float read_ms = 0.f;
  float h2d_ms = 0.f;
  float gray_ms = 0.f;
  float kernel_ms = 0.f;
  float d2h_ms = 0.f;
  float write_ms = 0.f;
};

namespace {

void Fail(int code, const std::string& message) {
  std::cerr << message << '\n';
  std::exit(code);
}

void CheckCuda(cudaError_t status) {
  if (status == cudaSuccess) {
    return;
  }
  std::cerr << "ошибка CUDA: " << cudaGetErrorString(status) << '\n';
  std::exit(1);
}

class GpuTimer {
 public:
  GpuTimer() {
    CheckCuda(cudaEventCreate(&start_));
    CheckCuda(cudaEventCreate(&stop_));
  }

  ~GpuTimer() {
    cudaEventDestroy(stop_);
    cudaEventDestroy(start_);
  }

  GpuTimer(const GpuTimer&) = delete;
  GpuTimer& operator=(const GpuTimer&) = delete;

  template <typename Fn>
  float Measure(Fn&& fn) {
    CheckCuda(cudaEventRecord(start_));
    fn();
    CheckCuda(cudaEventRecord(stop_));
    CheckCuda(cudaEventSynchronize(stop_));
    float ms = 0.f;
    CheckCuda(cudaEventElapsedTime(&ms, start_, stop_));
    return ms;
  }

 private:
  cudaEvent_t start_ = nullptr;
  cudaEvent_t stop_ = nullptr;
};

template <typename Fn>
float MeasureHostMs(Fn&& fn) {
  const auto t0 = std::chrono::steady_clock::now();
  fn();
  const auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<float, std::milli>(t1 - t0).count();
}

float MedianOf(std::vector<float> values) {
  if (values.empty()) {
    return 0.f;
  }
  std::sort(values.begin(), values.end());
  const std::size_t count = values.size();
  if (count % 2 == 1) {
    return values[count / 2];
  }
  return 0.5f * (values[count / 2 - 1] + values[count / 2]);
}

template <typename Fn>
float MeasureMedian(GpuTimer& timer, int repeats, Fn&& fn) {
  for (int i = 0; i < 3; ++i) {
    fn();
  }
  CheckCuda(cudaDeviceSynchronize());
  std::vector<float> samples(static_cast<std::size_t>(repeats));
  for (float& sample : samples) {
    sample = timer.Measure(fn);
  }
  return MedianOf(samples);
}

void PrintHelp() {
  std::cout
      << "Использование:\n"
      << "  submission --input <путь> --output <путь>\n"
      << "             [--mode global|shared|rows]\n"
      << "  submission --synthetic <W> <H> --output <путь> [--bench]\n"
      << "\n"
      << "Аргументы:\n"
      << "  --input <путь>     8-битный PNG без прозрачности, RGB или серый\n"
      << "  --output <путь>    одноканальный 8-битный PNG без прозрачности\n"
      << "  --mode <режим>     global (по умолчанию), shared или rows\n"
      << "  --block <Bx>x<By>  8x8, 16x16, 32x8 или 32x16, по умолчанию 16x16\n"
      << "  --repeats <int>    повторы ядра после прогрева, по умолчанию 100\n"
      << "  --synthetic W H    серый кадр на хосте, генератор с seed 42\n"
      << "  --bench            времена этапов; фильтр — только ядро Собеля\n"
      << "  --help             справка, код возврата 0\n"
      << "\n"
      << "Рамка результата равна нулю. Если сторона меньше 3, нули везде.\n"
      << "Неверный аргумент или вход — код 2. Ошибка CUDA или записи — код "
         "1.\n";
}

int ParseInt(const std::string& text) {
  char* end = nullptr;
  const long value = std::strtol(text.c_str(), &end, 10);
  if (end == text.c_str() || *end != '\0') {
    Fail(2, "ожидалось целое число, получено: " + text);
  }
  return static_cast<int>(value);
}

std::string NeedValue(int argc, char** argv, int& index,
                      const std::string& arg) {
  if (index + 1 >= argc) {
    Fail(2, "нет значения для " + arg);
  }
  return std::string(argv[++index]);
}

bool ParseBlock(const std::string& text, int& block_x, int& block_y) {
  const std::size_t sep = text.find('x');
  if (sep == std::string::npos ||
      text.find('x', sep + 1) != std::string::npos) {
    return false;
  }
  const std::string left = text.substr(0, sep);
  const std::string right = text.substr(sep + 1);
  if (left.empty() || right.empty()) {
    return false;
  }
  block_x = ParseInt(left);
  block_y = ParseInt(right);
  return true;
}

bool AllowedBlock(int block_x, int block_y) {
  if (block_x == 8 && block_y == 8) {
    return true;
  }
  if (block_x == 16 && block_y == 16) {
    return true;
  }
  if (block_x == 32 && block_y == 8) {
    return true;
  }
  return block_x == 32 && block_y == 16;
}

void ApplyArg(Args& args, int argc, char** argv, int& index) {
  const std::string arg = argv[index];
  if (arg == "--input") {
    args.input = NeedValue(argc, argv, index, arg);
  } else if (arg == "--output") {
    args.output = NeedValue(argc, argv, index, arg);
  } else if (arg == "--mode") {
    args.mode = NeedValue(argc, argv, index, arg);
  } else if (arg == "--block") {
    const std::string text = NeedValue(argc, argv, index, arg);
    if (!ParseBlock(text, args.block_x, args.block_y)) {
      Fail(2, "block задаётся как BxBy, например 16x16");
    }
  } else if (arg == "--repeats") {
    args.repeats = ParseInt(NeedValue(argc, argv, index, arg));
  } else if (arg == "--bench") {
    args.bench = true;
  } else if (arg == "--synthetic") {
    if (index + 2 >= argc) {
      Fail(2, "нет W H для --synthetic");
    }
    args.width = ParseInt(argv[++index]);
    args.height = ParseInt(argv[++index]);
    args.synthetic = true;
  } else {
    Fail(2, "неизвестный аргумент: " + arg);
  }
}

void Validate(const Args& args) {
  if (args.mode != "global" && args.mode != "shared" && args.mode != "rows") {
    Fail(2, "режим должен быть global, shared или rows");
  }
  if (!AllowedBlock(args.block_x, args.block_y)) {
    Fail(2, "block должен быть 8x8, 16x16, 32x8 или 32x16");
  }
  if (args.repeats <= 0) {
    Fail(2, "repeats должен быть больше нуля");
  }
  if (args.output.empty()) {
    Fail(2, "нужен аргумент --output");
  }
  if (!args.synthetic && args.input.empty()) {
    Fail(2, "нужны аргументы --input и --output");
  }
  if (args.synthetic && (args.width <= 0 || args.height <= 0)) {
    Fail(2, "W и H должны быть больше нуля");
  }
}

Args ParseArgs(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--help") {
      PrintHelp();
      std::exit(0);
    }
  }
  Args args;
  for (int i = 1; i < argc; ++i) {
    ApplyArg(args, argc, argv, i);
  }
  Validate(args);
  return args;
}

void FillSynthetic(Image& image, int width, int height) {
  image.width = width;
  image.height = height;
  image.channels = 1;
  image.pixels.resize(static_cast<std::size_t>(width) * height);
  std::uint32_t state = 42;
  for (std::uint8_t& pixel : image.pixels) {
    state = state * 1664525u + 1013904223u;
    pixel = static_cast<std::uint8_t>(state >> 24);
  }
}

float LoadImage(const Args& args, Image& image) {
  return MeasureHostMs([&]() {
    if (args.synthetic) {
      FillSynthetic(image, args.width, args.height);
      return;
    }
    std::string error;
    if (!LoadPng(args.input, image, error)) {
      Fail(2, error);
    }
  });
}

float WriteImage(const Args& args, const Image& image,
                 const std::vector<std::uint8_t>& edges) {
  return MeasureHostMs([&]() {
    std::string error;
    if (!SaveGrayPng(args.output, edges, image.width, image.height, error)) {
      Fail(1, error);
    }
  });
}

struct Buffers {
  std::uint8_t* src = nullptr;
  std::uint8_t* gray = nullptr;
  std::uint8_t* edges = nullptr;
};

void Allocate(Buffers& buf, const Image& image) {
  const std::size_t pixels =
      static_cast<std::size_t>(image.width) * image.height;
  CheckCuda(cudaMalloc(&buf.src, pixels * image.channels));
  CheckCuda(cudaMalloc(&buf.edges, pixels));
  if (image.channels == 1) {
    buf.gray = buf.src;
    return;
  }
  CheckCuda(cudaMalloc(&buf.gray, pixels));
}

void Release(Buffers& buf) {
  if (buf.gray != buf.src) {
    cudaFree(buf.gray);
  }
  cudaFree(buf.edges);
  cudaFree(buf.src);
}

void LaunchFilter(const Args& args, const std::uint8_t* gray,
                  std::uint8_t* edges, int width, int height) {
  if (args.mode == "shared") {
    LaunchSobelShared(gray, edges, width, height, args.block_x, args.block_y);
    return;
  }
  if (args.mode == "rows") {
    LaunchSobelRows(gray, edges, width, height, args.block_x, args.block_y);
    return;
  }
  LaunchSobelGlobal(gray, edges, width, height, args.block_x, args.block_y);
}

template <typename Fn>
float TimeCalls(GpuTimer& timer, const Args& args, Fn&& fn) {
  if (!args.bench) {
    fn();
    CheckCuda(cudaGetLastError());
    CheckCuda(cudaDeviceSynchronize());
    return 0.f;
  }
  return MeasureMedian(timer, args.repeats, [&]() {
    fn();
    CheckCuda(cudaGetLastError());
  });
}

void RunGray(const Args& args, const Image& image, Buffers& buf,
             GpuTimer& timer, Timings& timings) {
  if (image.channels == 1) {
    return;
  }
  timings.gray_ms = TimeCalls(timer, args, [&]() {
    LaunchGrayscale(buf.src, buf.gray, image.width, image.height);
  });
}

void RunSobel(const Args& args, const Image& image, Buffers& buf,
              GpuTimer& timer, Timings& timings) {
  const std::size_t bytes =
      static_cast<std::size_t>(image.width) * image.height;
  if (image.width < 3 || image.height < 3) {
    CheckCuda(cudaMemset(buf.edges, 0, bytes));
    return;
  }
  timings.kernel_ms = TimeCalls(timer, args, [&]() {
    LaunchFilter(args, buf.gray, buf.edges, image.width, image.height);
  });
}

void RunDevice(const Args& args, const Image& image,
               std::vector<std::uint8_t>& edges, Timings& timings) {
  Buffers buf;
  Allocate(buf, image);
  GpuTimer timer;
  timings.h2d_ms = timer.Measure([&]() {
    CheckCuda(cudaMemcpy(buf.src, image.pixels.data(), image.pixels.size(),
                         cudaMemcpyHostToDevice));
  });
  RunGray(args, image, buf, timer, timings);
  RunSobel(args, image, buf, timer, timings);
  timings.d2h_ms = timer.Measure([&]() {
    CheckCuda(cudaMemcpy(edges.data(), buf.edges, edges.size(),
                         cudaMemcpyDeviceToHost));
  });
  Release(buf);
}

void PrintSummary(const Args& args, const Image& image,
                  const Timings& timings) {
  std::cout << std::setprecision(9) << "mode=" << args.mode
            << " block=" << args.block_x << "x" << args.block_y
            << " w=" << image.width << " h=" << image.height
            << " read_ms=" << timings.read_ms << " h2d_ms=" << timings.h2d_ms
            << " gray_ms=" << timings.gray_ms
            << " kernel_ms=" << timings.kernel_ms
            << " d2h_ms=" << timings.d2h_ms << " write_ms=" << timings.write_ms
            << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  const Args args = ParseArgs(argc, argv);
  Image image;
  Timings timings;
  timings.read_ms = LoadImage(args, image);
  std::vector<std::uint8_t> edges(static_cast<std::size_t>(image.width) *
                                  image.height);
  RunDevice(args, image, edges, timings);
  timings.write_ms = WriteImage(args, image, edges);
  if (args.bench) {
    PrintSummary(args, image, timings);
  }
  return 0;
}
