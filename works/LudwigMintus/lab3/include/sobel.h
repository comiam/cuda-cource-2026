#ifndef CUDA_LAB3_SOBEL_H_
#define CUDA_LAB3_SOBEL_H_

#include <vector>

enum class Mode { kGlobal, kShared, kLinear, kWindow };

struct Image {
  int width;
  int height;
  std::vector<unsigned char> pixels;
};

Image RunSobel(const Image& input, Mode mode);

#endif  // CUDA_LAB3_SOBEL_H_
