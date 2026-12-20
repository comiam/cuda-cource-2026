#include "image.h"

#include <fstream>
#include <limits>
#include <stdexcept>

#include "lodepng.h"

namespace {

void CheckPng(unsigned error) {
  if (error != 0) {
    throw std::runtime_error(lodepng_error_text(error));
  }
}

void CheckFormat(const LodePNGColorMode& format) {
  if (format.bitdepth != 8 || format.key_defined ||
      (format.colortype != LCT_GREY && format.colortype != LCT_RGB)) {
    throw std::runtime_error(
        "expected an 8-bit RGB or grayscale PNG without transparency");
  }
}

std::vector<unsigned char> ToGray(const std::vector<unsigned char>& rgb) {
  std::vector<unsigned char> gray(rgb.size() / 3);
  for (std::size_t i = 0; i < gray.size(); ++i) {
    const auto* pixel = rgb.data() + 3 * i;
    gray[i] = (299 * pixel[0] + 587 * pixel[1] + 114 * pixel[2] + 500) / 1000;
  }
  return gray;
}

}  // namespace

Image ReadGrayPng(const char* path) {
  std::vector<unsigned char> file;
  CheckPng(lodepng::load_file(file, path));
  lodepng::State state;
  Image image{};
  CheckPng(lodepng_inspect(&image.width, &image.height, &state, file.data(),
                           file.size()));
  CheckFormat(state.info_png.color);
  if (image.width > std::numeric_limits<int>::max() - 32u ||
      image.height > std::numeric_limits<int>::max() - 32u) {
    throw std::runtime_error(
        "image dimensions exceed the supported coordinate range");
  }

  state.decoder.color_convert = 0;
  CheckPng(
      lodepng::decode(image.pixels, image.width, image.height, state, file));
  CheckFormat(state.info_png.color);
  if (state.info_png.color.colortype == LCT_RGB) {
    image.pixels = ToGray(image.pixels);
  }
  return image;
}

void WriteGrayPng(const char* path, const Image& image) {
  lodepng::State state;
  state.info_raw.colortype = LCT_GREY;
  state.info_raw.bitdepth = 8;
  state.info_png.color.colortype = LCT_GREY;
  state.info_png.color.bitdepth = 8;
  state.encoder.auto_convert = 0;

  std::vector<unsigned char> file;
  CheckPng(
      lodepng::encode(file, image.pixels, image.width, image.height, state));
  std::ofstream output(path, std::ios::binary);
  output.write(reinterpret_cast<const char*>(file.data()), file.size());
  output.close();
  if (!output) {
    throw std::runtime_error("could not write output PNG");
  }
}
