#pragma once
#include <cuda_runtime.h>

// Vertical outputs per interior thread. Rebuild after changing to 4, 16 or 32.
constexpr int pixels_per_thread = 8;

__global__ void SobelGlobal(const unsigned char *gray, unsigned char *edges,
                            int width, int height);
__global__ void SobelShared(const unsigned char *gray, unsigned char *edges,
                            int width, int height);

__global__ void SobelShared1x8(const unsigned char *gray, unsigned char *edges,
                               int width, int height);

__global__ void SobelShared1x8Strip(const unsigned char *gray,
                                    unsigned char *edges, int width,
                                    int height);
