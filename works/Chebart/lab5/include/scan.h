#pragma once

#include <vector>

struct Compaction {
  std::vector<int> h_indices;
  float gpu_ms = 0.0f;
};

Compaction CompactErrors(const int* d_mask, int n);
