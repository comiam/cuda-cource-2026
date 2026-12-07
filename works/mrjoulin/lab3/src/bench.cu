/**
 * @file bench.cu
 * @brief Measurements for the report (not needed for grading).
 *
 *   bench time [--sizes WxH,...] [--blocks WxH,...] [--rows N,...]
 *              [--repeats N]
 *       Sobel kernel time for every mode, block shape and rows-per-thread
 *       value on random gray images (shared runs only with 32x8).
 *   bench stages --input in.png --output out.png [--mode M] [--rows N]
 *                [--repeats N]
 *       Median time of every stage of the full pipeline on a real image.
 */

#include "sobel.h"

// CUDA runtime, standard library and the remaining project headers.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "cuda_utils.h"
#include "errors.h"
#include "image_io.h"

namespace lab3 {
namespace {

constexpr int warmup_runs = 3;
constexpr int default_repeats = 20;
constexpr unsigned random_seed = 2026;
constexpr double bytes_per_pixel = 2.0;  // one read and one write per pixel

const char* const default_sizes =
    "640x480,1280x851,1920x1080,3840x2160,7680x4320";
const char* const default_blocks = "8x8,16x16,32x4,32x8,32x16,32x32";
const char* const default_rows = "1,2,4,8";

using Clock = std::chrono::steady_clock;
using Args = std::map<std::string, std::string>;

// ---------------------------------------------------------------------------
// Statistics and clock
// ---------------------------------------------------------------------------

struct Stats {
  double median = 0.0;
  double min = 0.0;
  double max = 0.0;
};

Stats Summarize(std::vector<double> samples) {
  std::sort(samples.begin(), samples.end());
  const std::size_t n = samples.size();
  const double median =
      n % 2 == 1 ? samples[n / 2] : (samples[n / 2 - 1] + samples[n / 2]) / 2.0;
  return {median, samples.front(), samples.back()};
}

double MsSince(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

// ---------------------------------------------------------------------------
// Command line
// ---------------------------------------------------------------------------

// "--key value" pairs after the command name.
Args ParseArgs(int argc, char** argv) {
  Args args;
  for (int i = 2; i + 1 < argc; i += 2) {
    args[argv[i]] = argv[i + 1];
  }
  return args;
}

std::string Get(const Args& args, const std::string& key,
                const std::string& fallback) {
  const auto it = args.find(key);
  return it == args.end() ? fallback : it->second;
}

int GetInt(const Args& args, const std::string& key, int fallback) {
  return std::stoi(Get(args, key, std::to_string(fallback)));
}

std::vector<std::string> Split(const std::string& text) {
  std::vector<std::string> items;
  std::stringstream stream(text);
  std::string item;
  while (std::getline(stream, item, ',')) {
    items.push_back(item);
  }
  return items;
}

// "WxH" as two numbers.
dim3 ParseShape(const std::string& text) {
  const std::size_t sep = text.find('x');
  return dim3(std::stoi(text.substr(0, sep)), std::stoi(text.substr(sep + 1)));
}

Mode ParseMode(const std::string& name) {
  for (const Mode mode : all_modes) {
    if (name == ModeName(mode)) {
      return mode;
    }
  }
  throw InputError("unknown mode '" + name + "'");
}

// ---------------------------------------------------------------------------
// bench time: kernel time on random images
// ---------------------------------------------------------------------------

// Launch configurations of one `time` run.
struct Sweep {
  std::vector<dim3> blocks;
  std::vector<int> rows;
  int repeats = default_repeats;
};

Stats TimeSobel(Mode mode, dim3 block, int rows, const DeviceBytes& d_gray,
                const DeviceBytes& d_edges, int width, int height,
                int repeats) {
  const auto launch = [&] {
    LaunchSobel(mode, d_gray.Get(), d_edges.Get(), width, height, block, rows);
  };
  for (int i = 0; i < warmup_runs; ++i) {
    launch();
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  GpuTimer timer;
  std::vector<double> samples;
  for (int i = 0; i < repeats; ++i) {
    timer.Start();
    launch();
    samples.push_back(timer.StopMs());
  }
  return Summarize(samples);
}

void TimeSize(int width, int height, const Sweep& sweep) {
  const std::size_t pixel_count = static_cast<std::size_t>(width) * height;
  std::mt19937 rng(random_seed);
  std::uniform_int_distribution<int> value(0, 255);
  std::vector<std::uint8_t> gray(pixel_count);
  for (std::uint8_t& pixel : gray) {
    pixel = static_cast<std::uint8_t>(value(rng));
  }

  DeviceBytes d_gray(pixel_count);
  const DeviceBytes d_edges(pixel_count);
  d_gray.CopyFromHost(gray);

  for (const Mode mode : all_modes) {
    for (const dim3& block : sweep.blocks) {
      // shuffle needs block.x % 32 == 0 and shared a 32x8 block; skip other
      // shapes instead of failing the whole sweep.
      const bool default_block =
          block.x == default_block_x && block.y == default_block_y;
      if ((mode == Mode::Shuffle && block.x % 32 != 0) ||
          (mode == Mode::Shared && !default_block)) {
        continue;
      }
      for (const int rows : sweep.rows) {
        const Stats ms = TimeSobel(mode, block, rows, d_gray, d_edges, width,
                                   height, sweep.repeats);
        const double gb_s = bytes_per_pixel * pixel_count / ms.median / 1e6;
        std::printf("%5dx%-5d %-8s %2ux%-3u %4d %9.4f %9.4f %9.4f %8.1f\n",
                    width, height, ModeName(mode), block.x, block.y, rows,
                    ms.median, ms.min, ms.max, gb_s);
      }
    }
  }
}

int CommandTime(const Args& args) {
  Sweep sweep;
  sweep.repeats = GetInt(args, "--repeats", default_repeats);
  for (const std::string& block :
       Split(Get(args, "--blocks", default_blocks))) {
    sweep.blocks.push_back(ParseShape(block));
  }
  for (const std::string& rows : Split(Get(args, "--rows", default_rows))) {
    sweep.rows.push_back(std::stoi(rows));
  }

  std::printf(
      "# warmup %d, repeats %d, times in ms (median min max), GB/s"
      " = 2 bytes per pixel / median\n",
      warmup_runs, sweep.repeats);
  std::printf("%-11s %-8s %-6s %4s %9s %9s %9s %8s\n", "size", "mode", "block",
              "rows", "median", "min", "max", "GB/s");
  for (const std::string& size : Split(Get(args, "--sizes", default_sizes))) {
    const dim3 shape = ParseShape(size);
    TimeSize(static_cast<int>(shape.x), static_cast<int>(shape.y), sweep);
  }
  return EXIT_SUCCESS;
}

// ---------------------------------------------------------------------------
// bench stages: every stage of the full pipeline
// ---------------------------------------------------------------------------

// Per-stage samples of the full pipeline, one vector per stage.
struct StageSamples {
  std::vector<double> read;
  std::vector<double> upload;
  std::vector<double> gray;
  std::vector<double> sobel;
  std::vector<double> download;
  std::vector<double> write;
  std::vector<double> total;
};

void RunPipelineOnce(const Args& args, Mode mode, int rows, StageSamples& s) {
  const Clock::time_point start = Clock::now();
  Clock::time_point stage = start;
  const Image image = ReadPng(Get(args, "--input", ""));
  s.read.push_back(MsSince(stage));

  DeviceBytes d_input(image.pixels.size());
  DeviceBytes d_gray(PixelCount(image));
  const DeviceBytes d_edges(PixelCount(image));
  GpuTimer timer;

  timer.Start();
  d_input.CopyFromHost(image.pixels);
  s.upload.push_back(timer.StopMs());

  timer.Start();
  if (image.channels == 3) {
    LaunchGrayscale(d_input.Get(), d_gray.Get(), image.width, image.height);
  }
  s.gray.push_back(timer.StopMs());

  const std::uint8_t* d_source =
      image.channels == 3 ? d_gray.Get() : d_input.Get();
  timer.Start();
  LaunchSobel(mode, d_source, d_edges.Get(), image.width, image.height,
              dim3(default_block_x, default_block_y), rows);
  s.sobel.push_back(timer.StopMs());

  timer.Start();
  const std::vector<std::uint8_t> edges = d_edges.CopyToHost();
  s.download.push_back(timer.StopMs());

  stage = Clock::now();
  WriteGrayPng(Get(args, "--output", ""), image.width, image.height, edges);
  s.write.push_back(MsSince(stage));
  s.total.push_back(MsSince(start));
}

void PrintStage(const char* name, const std::vector<double>& samples) {
  const Stats ms = Summarize(samples);
  std::printf("%-10s %9.4f %9.4f %9.4f\n", name, ms.median, ms.min, ms.max);
}

int CommandStages(const Args& args) {
  if (Get(args, "--input", "").empty() || Get(args, "--output", "").empty()) {
    throw InputError("stages needs --input and --output");
  }
  const Mode mode = ParseMode(Get(args, "--mode", "global"));
  const int rows = GetInt(args, "--rows", default_rows_per_thread);
  const int repeats = GetInt(args, "--repeats", default_repeats);

  StageSamples warmup;
  for (int i = 0; i < warmup_runs; ++i) {
    RunPipelineOnce(args, mode, rows, warmup);
  }
  StageSamples s;
  for (int i = 0; i < repeats; ++i) {
    RunPipelineOnce(args, mode, rows, s);
  }

  std::printf("# mode %s, block %dx%d, rows %d, warmup %d, repeats %d, ms\n",
              ModeName(mode), default_block_x, default_block_y, rows,
              warmup_runs, repeats);
  std::printf("%-10s %9s %9s %9s\n", "stage", "median", "min", "max");
  PrintStage("read", s.read);
  PrintStage("h2d", s.upload);
  PrintStage("gray", s.gray);
  PrintStage("sobel", s.sobel);
  PrintStage("d2h", s.download);
  PrintStage("write", s.write);
  PrintStage("total", s.total);
  return EXIT_SUCCESS;
}

}  // namespace

int Main(int argc, char** argv) {
  const std::string command = argc > 1 ? argv[1] : "";
  try {
    const Args args = ParseArgs(argc, argv);
    if (command == "time") {
      return CommandTime(args);
    }
    if (command == "stages") {
      return CommandStages(args);
    }
    std::fprintf(stderr, "usage: %s time|stages [--key value ...]\n", argv[0]);
    return 2;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return EXIT_FAILURE;
  }
}

}  // namespace lab3

int main(int argc, char** argv) { return lab3::Main(argc, argv); }
