#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "lodepng.h"
#include "sobel.h"

namespace {

struct Options {
  std::string input;
  std::string output;
  Mode mode = Mode::kGlobal;
};

Mode ParseMode(const std::string& value) {
  if (value == "global") {
    return Mode::kGlobal;
  }
  if (value == "shared") {
    return Mode::kShared;
  }
  if (value == "shared-linear") {
    return Mode::kLinear;
  }
  if (value == "window") {
    return Mode::kWindow;
  }
  throw std::invalid_argument("Unknown mode: " + value);
}

bool ReadOptions(int argc, char** argv, Options& options) {
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string flag = argv[i];
    if (flag == "--input") {
      options.input = argv[i + 1];
    } else if (flag == "--output") {
      options.output = argv[i + 1];
    } else if (flag == "--mode") {
      options.mode = ParseMode(argv[i + 1]);
    } else {
      return false;
    }
  }
  return argc % 2 == 1 && !options.input.empty() && !options.output.empty();
}

Image ReadPng(const std::string& path) {
  lodepng::State state;
  state.decoder.color_convert = 0;
  unsigned width = 0;
  unsigned height = 0;
  std::vector<unsigned char> file;
  std::vector<unsigned char> raw;
  unsigned error = lodepng::load_file(file, path);
  if (!error) {
    error = lodepng::decode(raw, width, height, state, file);
  }
  if (error) {
    throw std::invalid_argument(lodepng_error_text(error));
  }
  const auto& color = state.info_png.color;
  if (color.bitdepth != 8 || color.key_defined ||
      (color.colortype != LCT_GREY && color.colortype != LCT_RGB) ||
      width > std::numeric_limits<int>::max() - 128 ||
      height > std::numeric_limits<int>::max() - 128) {
    throw std::invalid_argument(
        "Expected an 8-bit RGB or grayscale PNG without transparency");
  }
  Image image{static_cast<int>(width), static_cast<int>(height), {}};
  if (color.colortype == LCT_GREY) {
    image.pixels.swap(raw);
  } else {
    image.pixels.resize(raw.size() / 3);
    for (std::size_t i = 0; i < image.pixels.size(); ++i) {
      const auto* rgb = raw.data() + 3 * i;
      image.pixels[i] = static_cast<unsigned char>(
          (299 * rgb[0] + 587 * rgb[1] + 114 * rgb[2] + 500) / 1000);
    }
  }
  return image;
}

void WritePng(const std::string& path, const Image& image) {
  lodepng::State state;
  state.info_raw.colortype = state.info_png.color.colortype = LCT_GREY;
  state.info_raw.bitdepth = state.info_png.color.bitdepth = 8;
  state.encoder.auto_convert = 0;
  std::vector<unsigned char> file;
  const unsigned error = lodepng::encode(file, image.pixels.data(), image.width,
                                         image.height, state);
  if (error || lodepng::save_file(file, path)) {
    throw std::runtime_error("Cannot write output PNG " + path);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--help") {
    std::cout << "Usage: submission --input IMAGE.png --output EDGES.png "
                 "[--mode global|shared|shared-linear|window]\n"
              << "Input: 8-bit RGB or grayscale PNG without transparency.\n"
              << "Output: 8-bit grayscale PNG of the same size. "
                 "Default mode: global.\n";
    return 0;
  }
  try {
    Options options;
    if (!ReadOptions(argc, argv, options)) {
      std::cerr << "Invalid arguments. See --help.\n";
      return 2;
    }
    const Image image = ReadPng(options.input);
    WritePng(options.output, RunSobel(image, options.mode));
  } catch (const std::invalid_argument& error) {
    std::cerr << error.what() << '\n';
    return 2;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
