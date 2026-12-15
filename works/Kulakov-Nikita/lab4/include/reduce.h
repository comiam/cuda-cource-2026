#ifndef LAB4_REDUCE_H
#define LAB4_REDUCE_H

#include <cuda_runtime.h>

namespace lab4 {

constexpr int reduce_block = 256;
constexpr int reduce_grid_limit = 256;

int ReducePartialCount(int count);
void ReduceSum(const float *input, int count, float scale, float *partial,
               float *output);

}  // namespace lab4

#endif  // LAB4_REDUCE_H
