#pragma once

#include "common.h"

namespace lab5 {
void Affine(float* values, const float* bias, int n, int c, int spatial,
            bool relu, bool fused);
void Relu(float* values, int count);
void ReluBackward(float* grad, const float* output, int count);
void BiasGradient(const float* grad, float* bias_grad, int n, int c,
                  int spatial);
void Update(float* values, const float* grad, float* velocity, int count,
            float lr);
void LayerNorm(const float* x, const float* gamma, const float* beta, float* y,
               float* mean, float* inv, int n, int d);
void LayerNormBackward(const float* x, const float* gamma, const float* mean,
                       const float* inv, const float* dy, float* dx, float* dg,
                       float* db, int n, int d);
void CrossEntropy(const float* logits, const int* labels, float* prob,
                  float* loss, float* grad, int* prediction, int n);
std::vector<int> CompactErrors(const std::vector<int>& mask);
}  // namespace lab5
