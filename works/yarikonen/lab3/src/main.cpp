#include <charconv>
#include <chrono>
#include <climits>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../third_party/lodepng/system_header.h"
#include "gpu.hpp"

namespace {
using Clock = std::chrono::steady_clock;
using Pixels = std::vector<unsigned char>;

struct Args {
  const char *input = nullptr;
  const char *output = nullptr;
  Options options;
};

int Positive(std::string_view s) {
  int n;
  auto end = s.data() + s.size();
  auto result = std::from_chars(s.data(), end, n);
  if (result.ec != std::errc{} || result.ptr != end || n <= 0) {
    throw std::invalid_argument("Expected a positive integer");
  }
  return n;
}

Mode ParseMode(std::string_view value) {
  if (value == "global") {
    return Mode::global;
  }
  if (value == "shared") {
    return Mode::shared;
  }
  if (value == "shared1x8") {
    return Mode::shared1x8;
  }
  if (value == "shared1x8_strip") {
    return Mode::shared1x8_strip;
  }
  throw std::invalid_argument("Invalid mode");
}

Args ParseArgs(int argc, char **argv) {
  Args args;
  auto &opt = args.options;
  if (argc % 2 == 0) {
    throw std::invalid_argument("Missing argument value");
  }
  for (int i = 1; i < argc; i += 2) {
    std::string_view key = argv[i];
    std::string_view value = argv[i + 1];
    if (key == "--input") {
      args.input = argv[i + 1];
    } else if (key == "--output") {
      args.output = argv[i + 1];
    } else if (key == "--mode") {
      opt.mode = ParseMode(value);
    } else if (key == "--block-x") {
      opt.block_x = Positive(value);
    } else if (key == "--block-y") {
      opt.block_y = Positive(value);
    } else if (key == "--repeat") {
      opt.repeat = Positive(value);
    } else {
      throw std::invalid_argument("Invalid argument or mode");
    }
  }
  if (!args.input || !args.output || !*args.input || !*args.output ||
      opt.block_x > 1024 / opt.block_y) {
    throw std::invalid_argument("Missing path or invalid block size");
  }
  if (opt.mode == Mode::shared1x8 && opt.block_x < 3) {
    throw std::invalid_argument("shared1x8 requires --block-x >= 3");
  }
  return args;
}

struct Image {
  unsigned width = 0;
  unsigned height = 0;
  bool rgb = false;
};

Pixels ReadPng(const char *path, Image &image) {
  Pixels file, pixels;
  lodepng::State state;
  unsigned error = lodepng::load_file(file, path);
  if (!error) {
    error = lodepng_inspect(&image.width, &image.height, &state, file.data(),
                            file.size());
  }
  if (error) {
    throw std::invalid_argument(lodepng_error_text(error));
  }
  const auto &color = state.info_png.color;
  image.rgb = color.colortype == LCT_RGB;
  if ((!image.rgb && color.colortype != LCT_GREY) || color.bitdepth != 8 ||
      image.width > INT_MAX / image.height) {
    throw std::invalid_argument("Expected an 8-bit RGB or grayscale PNG");
  }
  state.decoder.color_convert = 0;
  error = lodepng::decode(pixels, image.width, image.height, state, file);
  if (error || state.info_png.color.key_defined) {
    throw std::invalid_argument(error ? lodepng_error_text(error)
                                      : "Transparent PNG");
  }
  return pixels;
}

void WritePng(const char *path, const Image &image, const Pixels &edges) {
  lodepng::State state;
  state.info_raw.colortype = LCT_GREY;
  state.info_png.color.colortype = LCT_GREY;
  state.encoder.auto_convert = 0;
  Pixels file;
  unsigned error =
      lodepng::encode(file, edges, image.width, image.height, state);
  if (!error) {
    error = lodepng::save_file(file, path);
  }
  if (error) {
    throw std::runtime_error(lodepng_error_text(error));
  }
}

Pixels Grayscale(const Pixels &rgb) {
  Pixels gray(rgb.size() / 3);
  for (size_t i = 0; i < gray.size(); ++i) {
    int r = rgb[3 * i];
    int g = rgb[3 * i + 1];
    int b = rgb[3 * i + 2];
    gray[i] = (299 * r + 587 * g + 114 * b + 500) / 1000;
  }
  return gray;
}

double Ms(Clock::time_point start, Clock::time_point stop) {
  return std::chrono::duration<double, std::milli>(stop - start).count();
}

void Run(const Args &args) {
  auto start = Clock::now();
  Image image;
  Pixels pixels = ReadPng(args.input, image);
  auto read = Clock::now();
  if (image.rgb) {
    pixels = Grayscale(pixels);
  }
  auto gray = Clock::now();
  Pixels edges(pixels.size());
  Times t = RunGpu(pixels.data(), edges.data(), image.width, image.height,
                   args.options);
  auto write = Clock::now();
  WritePng(args.output, image, edges);
  auto end = Clock::now();
  std::cout << "read_ms=" << Ms(start, read) << " gray_ms=" << Ms(read, gray)
            << " h2d_ms=" << t.h2d << " kernel_ms=" << t.kernel
            << " d2h_ms=" << t.d2h << " write_ms=" << Ms(write, end)
            << " total_ms=" << Ms(start, end) << '\n';
}
}  // namespace

int main(int argc, char **argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    std::cout
        << "submission --input input.png --output edges.png "
           "[--mode global|shared|shared1x8|shared1x8_strip] [--block-x "
           "16] [--block-y 16] "
           "[--repeat 1]\n"
           "8-bit RGB or gray PNG without alpha -> 8-bit gray PNG. Default: "
           "global.\n"
           "shared1x8 requires block-x >= 3 (two halo columns).\n"
           "Block dimensions: up to 1024 threads. Repeat > 1 adds one "
           "warmup.\n";
    return 0;
  }
  try {
    Run(ParseArgs(argc, argv));
  } catch (const std::invalid_argument &e) {
    std::cerr << e.what() << '\n';
    return 2;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
