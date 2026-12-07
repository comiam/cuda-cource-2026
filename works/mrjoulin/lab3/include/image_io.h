/**
 * @file image_io.h
 * @brief PNG reading and writing on top of LodePNG.
 */

#ifndef LAB3_IMAGE_IO_H
#define LAB3_IMAGE_IO_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace lab3 {

/** 8-bit image with interleaved channels: 1 (gray) or 3 (RGB). */
struct Image {
  int width = 0;
  int height = 0;
  int channels = 0;
  std::vector<std::uint8_t> pixels;
};

/** width * height, the size of one channel in bytes. */
inline std::size_t PixelCount(const Image& image) {
  return static_cast<std::size_t>(image.width) * image.height;
}

/**
 * Reads an 8-bit gray or RGB PNG without transparency. Anything else (alpha,
 * palette, 16-bit, broken file) throws InputError.
 */
Image ReadPng(const std::string& path);

/** Writes a single-channel 8-bit PNG. Throws RuntimeFailure on failure. */
void WriteGrayPng(const std::string& path, int width, int height,
                  const std::vector<std::uint8_t>& pixels);

}  // namespace lab3

#endif  // LAB3_IMAGE_IO_H
