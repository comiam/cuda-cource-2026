#ifndef TEST_H
#define TEST_H

#include <string>

struct ComparisonResult {
  bool passed;
  float error;
  int error_count;
  std::string message;
};

ComparisonResult CompareImages(const unsigned char* computed,
                               const unsigned char* reference, int width,
                               int height, int tolerance = 5);

unsigned char* GenerateTestData(int width, int height, int seed);

#endif  // TEST_H
