/**
 * @file image_io.cpp
 * @brief PNG reading and writing on top of LodePNG.
 */

#include "image_io.h"

// Standard library, project and LodePNG headers.
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

#include "errors.h"
#include "lodepng.h"

namespace lab3 {
namespace {

// 1 for 8-bit gray, 3 for 8-bit RGB, 0 for anything we do not accept.
int ChannelCount(const LodePNGColorMode& color) {
  if (color.bitdepth != 8 || color.key_defined != 0) {
    return 0;
  }
  if (color.colortype == LCT_GREY) {
    return 1;
  }
  return color.colortype == LCT_RGB ? 3 : 0;
}

std::string UnsupportedFormat(const std::string& path) {
  return path + ": expected an 8-bit gray or RGB PNG without transparency";
}

}  // namespace

Image ReadPng(const std::string& path) {
  std::vector<unsigned char> file;
  unsigned err = lodepng::load_file(file, path);
  if (err != 0) {
    throw InputError("cannot read " + path + ": " + lodepng_error_text(err));
  }

  // The header tells the color type, so the decoder can keep it as is.
  unsigned width = 0;
  unsigned height = 0;
  lodepng::State state;
  err = lodepng_inspect(&width, &height, &state, file.data(), file.size());
  if (err != 0) {
    throw InputError(path + ": not a PNG file (" + lodepng_error_text(err) +
                     ")");
  }
  const int channels = ChannelCount(state.info_png.color);
  if (channels == 0) {
    throw InputError(UnsupportedFormat(path));
  }
  state.info_raw.colortype = state.info_png.color.colortype;
  state.info_raw.bitdepth = 8;

  Image image;
  err = lodepng::decode(image.pixels, width, height, state, file);
  if (err != 0) {
    throw InputError(path + ": " + lodepng_error_text(err));
  }
  // A tRNS chunk (transparent color key) is only known after decoding.
  if (ChannelCount(state.info_png.color) == 0) {
    throw InputError(UnsupportedFormat(path));
  }
  image.width = static_cast<int>(width);
  image.height = static_cast<int>(height);
  image.channels = channels;
  return image;
}

void WriteGrayPng(const std::string& path, int width, int height,
                  const std::vector<std::uint8_t>& pixels) {
  const std::filesystem::path parent =
      std::filesystem::path(path).parent_path();
  if (!parent.empty()) {
    std::error_code ignored;  // save_file reports the real problem below
    std::filesystem::create_directories(parent, ignored);
  }

  // Without auto_convert LodePNG keeps 8-bit gray even for flat images.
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
    throw RuntimeFailure("cannot write " + path + ": " +
                         lodepng_error_text(err));
  }
}

}  // namespace lab3
