#pragma once
#include <string>

#include "network.h"

struct Options {
  std::string mode = "eval", input, output, history;
  int epochs = 20, batch = 64, seed = 42;
  float lr = 0.001f;
  bool cpu = false, shuffle = true;
};
struct Image {
  unsigned char coarse, label, rgb[pixels];
};
std::vector<Image> ReadImages(const std::string &path);
void Save(const std::string &path, const Net &net);
void Load(const std::string &path, Net &net);
void ValidatePaths(const Options &options, const std::string &model);
void Write(const std::string &path, const std::vector<int> &predictions);
