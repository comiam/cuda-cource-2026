#include <algorithm>
#include <array>
#include <chrono>
#include <exception>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "sobel.h"

namespace {

using Clock = std::chrono::steady_clock;
using Times = std::array<double, 4>;
constexpr int kRepeats = 21;

struct Size {
  int width;
  int height;
};

struct Variant {
  const char* name;
  Filter filter;
};

constexpr std::array<Variant, 4> kVariants{{
    {"global", Filter::kGlobal},
    {"global-sliding", Filter::kGlobalSliding},
    {"shared-linear", Filter::kSharedLinear},
    {"shared-rows", Filter::kSharedRows},
}};

class Event {
 public:
  Event() { CheckCuda(cudaEventCreate(&event_), "cudaEventCreate"); }
  ~Event() { cudaEventDestroy(event_); }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;

  cudaEvent_t Get() const { return event_; }

 private:
  cudaEvent_t event_{};
};

std::vector<unsigned char> MakeInput(Size size) {
  std::vector<unsigned char> input(static_cast<std::size_t>(size.width) *
                                   size.height);
  std::mt19937 generator(2026);
  for (auto& pixel : input) {
    pixel = static_cast<unsigned char>(generator() & 255u);
  }
  return input;
}

struct Buffers {
  explicit Buffers(Size size)
      : pixels(MakeInput(size)),
        result(pixels.size()),
        input(pixels.size()),
        output(pixels.size()) {}

  std::vector<unsigned char> pixels;
  std::vector<unsigned char> result;
  DeviceImage input;
  DeviceImage output;
};

double Milliseconds(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - begin).count();
}

Times MeasureCycle(Buffers& buffers, Size size, Filter filter, dim3 block,
                   const Event& begin, const Event& end) {
  const auto start = Clock::now();
  buffers.input.Upload(buffers.pixels.data());
  CheckCuda(cudaDeviceSynchronize(), "H2D completion");
  const auto after_upload = Clock::now();
  CheckCuda(cudaEventRecord(begin.Get()), "record filter start");
  LaunchSobel(buffers.input, buffers.output, size.width, size.height, filter,
              block);
  CheckCuda(cudaEventRecord(end.Get()), "record filter finish");
  CheckCuda(cudaEventSynchronize(end.Get()), "filter completion");
  const auto after_filter = Clock::now();
  buffers.output.Download(buffers.result.data());
  const auto finish = Clock::now();
  float filter_ms = 0;
  CheckCuda(cudaEventElapsedTime(&filter_ms, begin.Get(), end.Get()),
            "cudaEventElapsedTime");
  return {Milliseconds(start, after_upload), filter_ms,
          Milliseconds(after_filter, finish), Milliseconds(start, finish)};
}

void PrintMeasurement(Buffers& buffers, Size size, Variant variant,
                      dim3 block) {
  const Event begin;
  const Event end;
  for (int i = 0; i < 5; ++i) {
    MeasureCycle(buffers, size, variant.filter, block, begin, end);
  }
  std::array<Times, kRepeats> samples;
  for (auto& sample : samples) {
    sample = MeasureCycle(buffers, size, variant.filter, block, begin, end);
  }
  std::cout << "| " << size.width << 'x' << size.height << " | " << variant.name
            << " | " << block.x << 'x' << block.y << " |";
  for (std::size_t stage = 0; stage < samples.front().size(); ++stage) {
    std::array<double, kRepeats> values;
    for (int i = 0; i < kRepeats; ++i) {
      values[i] = samples[i][stage];
    }
    std::sort(values.begin(), values.end());
    std::cout << ' ' << values[kRepeats / 2] << " |";
  }
  std::cout << '\n';
}

void CheckVariant(Buffers& buffers, Size size, Filter filter, dim3 block,
                  const std::vector<unsigned char>& reference) {
  // Every unwritten pixel must differ from the reference.
  std::transform(reference.begin(), reference.end(), buffers.result.begin(),
                 [](unsigned char pixel) { return pixel ^ 255; });
  buffers.output.Upload(buffers.result.data());
  LaunchSobel(buffers.input, buffers.output, size.width, size.height, filter,
              block);
  buffers.output.Download(buffers.result.data());
  if (buffers.result != reference) {
    throw std::runtime_error("benchmark output differs from global 16x16");
  }
}

std::vector<unsigned char> Reference(Buffers& buffers, Size size) {
  buffers.input.Upload(buffers.pixels.data());
  LaunchSobel(buffers.input, buffers.output, size.width, size.height,
              Filter::kGlobal, dim3(16, 16));
  buffers.output.Download(buffers.result.data());
  return buffers.result;
}

void BenchSize(Size size) {
  Buffers buffers(size);
  const auto reference = Reference(buffers, size);

  for (dim3 block : {dim3(8, 8), dim3(16, 16), dim3(32, 8)}) {
    for (Variant variant : kVariants) {
      CheckVariant(buffers, size, variant.filter, block, reference);
      PrintMeasurement(buffers, size, variant, block);
    }
  }
}

bool Profile(std::string_view name) {
  for (Variant variant : kVariants) {
    if (name == variant.name) {
      const Size size{3840, 2160};
      Buffers buffers(size);
      buffers.input.Upload(buffers.pixels.data());
      LaunchSobel(buffers.input, buffers.output, size.width, size.height,
                  variant.filter, dim3(32, 8));
      buffers.output.Download(buffers.result.data());
      return true;
    }
  }
  return false;
}

void RunBenchmarks() {
  for (Size size :
       {Size{1, 1}, Size{2, 17}, Size{19, 2}, Size{3, 3}, Size{33, 17}}) {
    Buffers buffers(size);
    const auto reference = Reference(buffers, size);
    CheckVariant(buffers, size, Filter::kGlobalSliding, dim3(32, 8), reference);
  }
  std::cout << std::fixed << std::setprecision(6)
            << "| Размер | Вариант | Блок | H2D, мс | Фильтр GPU, мс | D2H, мс "
               "| Цикл CPU, мс |\n"
            << "| --- | --- | --- | --- | --- | --- | --- |\n";
  for (Size size : {Size{641, 479}, Size{1920, 1080}, Size{3840, 2160}}) {
    BenchSize(size);
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 1) {
      RunBenchmarks();
      return 0;
    }
    if (argc == 3 && std::string_view(argv[1]) == "--profile" &&
        Profile(argv[2])) {
      return 0;
    }
    std::cerr << "Usage: lab3_bench [--profile "
                 "global|global-sliding|shared-linear|shared-rows]\n";
    return 2;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
