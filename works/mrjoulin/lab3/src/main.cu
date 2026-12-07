/**
 * @file main.cu
 * @brief Lab 3 submission: Sobel edge map of a PNG image.
 *
 * Reads an 8-bit gray or RGB PNG from --input, converts it to gray and runs
 * the Sobel filter on the GPU, then writes a single-channel PNG to --output.
 * Logs go to stdout, errors to stderr. Exit codes: 0 success, 1 runtime
 * error, 2 bad arguments or input.
 */

#include "sobel.h"

// CUDA runtime, standard library and the remaining project headers.
#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

#include "cuda_utils.h"
#include "errors.h"
#include "image_io.h"

namespace lab3 {
namespace {

constexpr int exit_bad_input = 2;
constexpr int max_threads_per_block = 1024;

using Clock = std::chrono::steady_clock;

struct Options {
  std::string input_path;
  std::string output_path;
  Mode mode = Mode::Global;
  dim3 block{default_block_x, default_block_y};
  int rows = default_rows_per_thread;
};

// Times of one run. GPU stages come from CUDA events, file stages from a
// CPU clock.
struct StageTimes {
  double read_ms = 0.0;
  float upload_ms = 0.0f;
  float gray_ms = 0.0f;
  float sobel_ms = 0.0f;
  float download_ms = 0.0f;
  double write_ms = 0.0;
};

// ---------------------------------------------------------------------------
// Command line
// ---------------------------------------------------------------------------

void PrintUsage(const char* program) {
  std::printf(
      "Usage: %s --input <in.png> --output <out.png> [--mode <mode>]"
      " [--block WxH] [--rows N]\n"
      "       %s --help\n"
      "\n"
      "Sobel edge detection on the GPU.\n"
      "\n"
      "Arguments:\n"
      "  --input <file>   8-bit PNG without transparency, RGB or gray\n"
      "  --output <file>  result: single-channel 8-bit PNG of the same size\n"
      "  --mode <mode>    global - each thread reads its 3x3 window from\n"
      "                            global memory (default)\n"
      "                   shared - the block loads a tile with a 1-pixel halo\n"
      "                            into shared memory first\n"
      "                   shuffle - horizontal neighbours of the window come\n"
      "                             from other lanes of the warp with "
      "shuffles\n"
      "  --block <WxH>    thread block shape, default %dx%d, W*H <= 1024;\n"
      "                   shuffle needs W %% 32 == 0 (one warp per row)\n"
      "                   shared only runs with 32x8\n"
      "  --rows <N>       pixels per thread along a column: 1, 2, 4 or 8,\n"
      "                   default %d\n"
      "\n"
      "RGB is converted with Y = (299 R + 587 G + 114 B + 500) / 1000.\n"
      "Output: sqrt(Gx^2 + Gy^2) rounded to nearest and clamped to 255,\n"
      "0 on the outer frame (the whole image if width or height < 3).\n"
      "Exit codes: 0 success, 1 runtime error, 2 bad arguments or input.\n",
      program, program, default_block_x, default_block_y,
      default_rows_per_thread);
}

Mode ParseMode(const std::string& name) {
  for (const Mode mode : all_modes) {
    if (name == ModeName(mode)) {
      return mode;
    }
  }
  throw InputError("unknown mode '" + name +
                   "' (use global, shared or shuffle)");
}

int ParsePositive(const std::string& text) {
  char* end = nullptr;
  const long value = std::strtol(text.c_str(), &end, 10);
  if (text.empty() || *end != '\0' || value <= 0 ||
      value > max_threads_per_block) {
    return 0;
  }
  return static_cast<int>(value);
}

dim3 ParseBlock(const std::string& text) {
  const std::size_t sep = text.find('x');
  const bool has_sep = sep != std::string::npos;
  const int x = has_sep ? ParsePositive(text.substr(0, sep)) : 0;
  const int y = has_sep ? ParsePositive(text.substr(sep + 1)) : 0;
  if (x == 0 || y == 0 || x * y > max_threads_per_block) {
    throw InputError("bad block '" + text + "' (use WxH with W*H <= 1024)");
  }
  return dim3(x, y);
}

int ParseRows(const std::string& text) {
  const int rows = ParsePositive(text);
  if (!IsSupportedRows(rows)) {
    throw InputError("bad rows '" + text + "' (use 1, 2, 4 or 8)");
  }
  return rows;
}

// The shuffle kernel exchanges neighbours inside a warp, so a warp must cover
// one row of the image. The shared kernel has a compile-time 32x8 tile.
void CheckBlockForMode(const Options& options) {
  if (options.mode == Mode::Shuffle && options.block.x % 32 != 0) {
    throw InputError("mode 'shuffle' needs a --block with W % 32 == 0");
  }
  const bool default_block =
      options.block.x == default_block_x && options.block.y == default_block_y;
  if (options.mode == Mode::Shared && !default_block) {
    throw InputError("mode 'shared' only runs with --block 32x8");
  }
}

Options ParseArgs(const std::vector<std::string>& args) {
  Options options;
  for (std::size_t i = 0; i < args.size(); i += 2) {
    const std::string& flag = args[i];
    if (i + 1 >= args.size()) {
      throw InputError("missing value for " + flag);
    }
    const std::string& value = args[i + 1];
    if (flag == "--input") {
      options.input_path = value;
    } else if (flag == "--output") {
      options.output_path = value;
    } else if (flag == "--mode") {
      options.mode = ParseMode(value);
    } else if (flag == "--block") {
      options.block = ParseBlock(value);
    } else if (flag == "--rows") {
      options.rows = ParseRows(value);
    } else {
      throw InputError("unknown argument '" + flag + "'");
    }
  }
  if (options.input_path.empty() || options.output_path.empty()) {
    throw InputError("--input and --output are required");
  }
  CheckBlockForMode(options);
  return options;
}

// ---------------------------------------------------------------------------
// Pipeline
// ---------------------------------------------------------------------------

double MsSince(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

// Puts the gray image into d_gray: RGB goes through the grayscale kernel,
// gray input is copied as is.
void UploadGray(const Image& image, const DeviceBytes& d_gray, GpuTimer& timer,
                StageTimes& times) {
  if (image.channels == 1) {
    timer.Start();
    CUDA_CHECK(cudaMemcpy(d_gray.Get(), image.pixels.data(),
                          image.pixels.size(), cudaMemcpyHostToDevice));
    times.upload_ms = timer.StopMs();
    return;
  }
  DeviceBytes d_rgb(image.pixels.size());
  timer.Start();
  d_rgb.CopyFromHost(image.pixels);
  times.upload_ms = timer.StopMs();

  timer.Start();
  LaunchGrayscale(d_rgb.Get(), d_gray.Get(), image.width, image.height);
  times.gray_ms = timer.StopMs();
}

void PrintRunLog(const Options& options, const Image& image,
                 const StageTimes& times) {
  std::printf(
      "mode=%s size=%dx%d channels=%d block=%ux%u rows=%d "
      "read_ms=%.3f h2d_ms=%.3f gray_ms=%.3f "
      "sobel_ms=%.3f d2h_ms=%.3f write_ms=%.3f output=%s\n",
      ModeName(options.mode), image.width, image.height, image.channels,
      options.block.x, options.block.y, options.rows, times.read_ms,
      times.upload_ms, times.gray_ms, times.sobel_ms, times.download_ms,
      times.write_ms, options.output_path.c_str());
}

int Run(const Options& options) {
  StageTimes times;
  Clock::time_point start = Clock::now();
  const Image image = ReadPng(options.input_path);
  times.read_ms = MsSince(start);

  int device_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&device_count));
  if (device_count == 0) {
    throw RuntimeFailure("no CUDA device found");
  }

  const DeviceBytes d_gray(PixelCount(image));
  const DeviceBytes d_edges(PixelCount(image));
  GpuTimer timer;
  UploadGray(image, d_gray, timer, times);

  timer.Start();
  LaunchSobel(options.mode, d_gray.Get(), d_edges.Get(), image.width,
              image.height, options.block, options.rows);
  times.sobel_ms = timer.StopMs();

  timer.Start();
  const std::vector<std::uint8_t> edges = d_edges.CopyToHost();
  times.download_ms = timer.StopMs();

  start = Clock::now();
  WriteGrayPng(options.output_path, image.width, image.height, edges);
  times.write_ms = MsSince(start);

  PrintRunLog(options, image, times);
  return EXIT_SUCCESS;
}

}  // namespace

int Main(int argc, char** argv) {
  const std::vector<std::string> args(argv + 1, argv + argc);
  for (const std::string& arg : args) {
    if (arg == "--help" || arg == "-h") {
      PrintUsage(argv[0]);
      return EXIT_SUCCESS;
    }
  }

  try {
    return Run(ParseArgs(args));
  } catch (const InputError& error) {
    std::fprintf(stderr, "error: %s\nRun with --help for usage.\n",
                 error.what());
    return exit_bad_input;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "runtime error: %s\n", error.what());
    return EXIT_FAILURE;
  }
}

}  // namespace lab3

int main(int argc, char** argv) { return lab3::Main(argc, argv); }
