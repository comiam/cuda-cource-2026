#pragma once

enum class Mode { global, shared, shared1x8, shared1x8_strip };

struct Options {
  Mode mode = Mode::global;
  int block_x = 16;
  int block_y = 16;
  int repeat = 1;
};

struct Times {
  float h2d, kernel, d2h;
};

Times RunGpu(const unsigned char *h_gray, unsigned char *h_edges, int width,
             int height, const Options &options);
