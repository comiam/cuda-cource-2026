#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>

#include "test.cuh"

ComparisonResult CompareImages(const unsigned char* computed,
                               const unsigned char* reference, int width,
                               int height, int tolerance) {
  ComparisonResult result{true, 0.0, 0, ""};
  size_t pixels = static_cast<size_t>(width) * height;

  for (size_t i = 0; i < pixels; i++) {
    int error = std::abs(static_cast<int>(computed[i]) -
                         static_cast<int>(reference[i]));
    bool mask = i == 0 || i == width - 1 || i == 0 || i == height - 1;

    if ((mask && computed[i] != 0) || error > tolerance) {
      result.error = error;
    }

    if (error > tolerance) {
      result.passed = false;
      result.error_count++;

      if (result.error_count <= 5) {
        std::cout << "Index: " << i
                  << ", computed: " << static_cast<int>(computed[i])
                  << ", reference: " << static_cast<int>(reference[i])
                  << ", error: " << error << ", tolerance: " << tolerance
                  << '\n';
      }
    }
  }

  if (result.passed) {
    result.message = "PASSED (error = " + std::to_string(result.error) + ")";
  } else {
    result.message = "FAILED (errors = " + std::to_string(result.error_count) +
                     ", max_error = " + std::to_string(result.error) + ")";
  }

  return result;
}

unsigned char* GenerateTestData(int width, int height, int seed) {
  size_t pixels = static_cast<size_t>(width) * height;
  unsigned char* data = new unsigned char[pixels];

  srand(seed);

  for (size_t i = 0; i < pixels; ++i) {
    data[i] = static_cast<unsigned char>(rand() % 256);
  }

  return data;
}