#ifndef KERNEL_H
#define KERNEL_H

#include <cuda_runtime.h>

#include <cmath>
#include <iostream>

void Check(cudaError_t err);

__device__ unsigned char CalcSobelValue(int x0y0, int x1y0, int x2y0, int x0y1,
                                        int x2y1, int x0y2, int x1y2, int x2y2);

__global__ void SobelGlobal(unsigned char *img, unsigned char *out, int width,
                            int height);

__global__ void SobelShared(unsigned char *img, unsigned char *out, int width,
                            int height);

template <int BX, int BY>
__global__ void SobelSharedOptimized(unsigned char *img, unsigned char *out,
                                     int width, int height);

#endif  // KERNEL_H