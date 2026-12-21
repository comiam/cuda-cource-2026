#pragma once

#include <string>
#include <vector>

#include "model.h"

struct Options {
  std::string input, output;
  std::string mode = "eval";
  int epochs = 2000;
  int batch = 64;
  int seed = 42;
  float lr = 0.03f;
  bool sync_loss = false;
};

struct Data {
  std::vector<float> h_x, h_y;
};

void Train(const Options &options, const Data &data, Parameters &p,
           const TanhLayer &layer);
std::vector<float> Predict(const Data &data, const Parameters &p,
                           const TanhLayer &layer);
