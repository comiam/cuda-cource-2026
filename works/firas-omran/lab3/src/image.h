#ifndef LAB3_IMAGE_H_
#define LAB3_IMAGE_H_

#include <vector>

struct Image {
  unsigned width;
  unsigned height;
  std::vector<unsigned char> pixels;
};

Image ReadGrayPng(const char* path);
void WriteGrayPng(const char* path, const Image& image);

#endif  // LAB3_IMAGE_H_
