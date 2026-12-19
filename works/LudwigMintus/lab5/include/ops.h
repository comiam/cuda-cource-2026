#ifndef CUDA_LAB5_OPS_H_
#define CUDA_LAB5_OPS_H_

#include "network.h"

void Normalize(const unsigned char* pixels, float* input, int count);
void BiasRelu(float* values, const float* bias, int count, int channels,
              int spatial, bool relu);
void ReluGradient(const float* output, float* gradient, int count);
void LayerNorm(const float* x, const float* gamma, const float* beta, float* y,
               float* stats, int n);
void LayerNormGrad(const float* x, const float* gamma, const float* dy,
                   const float* stats, float* dx, float* dgamma, float* dbeta,
                   int n);
void CrossEntropy(const float* logits, const int* labels, float* loss,
                  int* prediction, float* dx, int n);
void AccumulateStats(const float* loss, const int* prediction,
                     const int* labels, float* stats, int n);
void Adam(float* w, const float* grad, float* first, float* second, int count,
          float lr, float correction1, float correction2);
void MarkErrors(const int* prediction, const int* labels, int* mask, int count);
CompactResult Compact(const int* mask, int count);

#endif  // CUDA_LAB5_OPS_H_
