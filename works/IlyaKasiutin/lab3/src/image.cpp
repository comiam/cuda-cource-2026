#include "image.h"

#include <lodepng.h>

#include <string>
#include <vector>

namespace {

int ChannelCount(const LodePNGColorMode& color) {
  if (color.bitdepth != 8 || color.key_defined != 0) {
    return 0;
  }
  if (color.colortype == LCT_GREY) {
    return 1;
  }
  if (color.colortype == LCT_RGB) {
    return 3;
  }
  return 0;
}

bool Rejected(const std::string& path, std::string& error) {
  error = "нужен 8-битный PNG без прозрачности, RGB или серый: " + path;
  return false;
}

}  // namespace

bool LoadPng(const std::string& path, Image& image, std::string& error) {
  std::vector<unsigned char> file;
  unsigned err = lodepng::load_file(file, path);
  if (err != 0) {
    error = "не удалось открыть входной файл: " + path;
    return false;
  }

  unsigned width = 0;
  unsigned height = 0;
  lodepng::State state;
  err = lodepng_inspect(&width, &height, &state, file.data(), file.size());
  if (err != 0) {
    error = "не PNG: " + path;
    return false;
  }
  const int channels = ChannelCount(state.info_png.color);
  if (channels == 0) {
    return Rejected(path, error);
  }

  state.info_raw.colortype = state.info_png.color.colortype;
  state.info_raw.bitdepth = 8;
  err = lodepng::decode(image.pixels, width, height, state, file);
  if (err != 0 || ChannelCount(state.info_png.color) == 0) {
    return Rejected(path, error);
  }
  if (width > 0x7fffffffu || height > 0x7fffffffu) {
    return Rejected(path, error);
  }

  image.width = static_cast<int>(width);
  image.height = static_cast<int>(height);
  image.channels = channels;
  const std::size_t count =
      static_cast<std::size_t>(image.width) * image.height * channels;
  if (image.pixels.size() != count) {
    return Rejected(path, error);
  }
  return true;
}

bool SaveGrayPng(const std::string& path,
                 const std::vector<std::uint8_t>& pixels, int width, int height,
                 std::string& error) {
  lodepng::State state;
  state.info_raw.colortype = LCT_GREY;
  state.info_raw.bitdepth = 8;
  state.info_png.color.colortype = LCT_GREY;
  state.info_png.color.bitdepth = 8;
  state.encoder.auto_convert = 0;

  std::vector<unsigned char> png;
  unsigned err = lodepng::encode(png, pixels, static_cast<unsigned>(width),
                                 static_cast<unsigned>(height), state);
  if (err == 0) {
    err = lodepng::save_file(png, path);
  }
  if (err != 0) {
    error = "не удалось открыть файл результата: " + path;
    return false;
  }
  return true;
}
