#pragma once

#include <vector>

void Normalize(const float *x, const float *gamma, const float *beta,
               float *norm, float *inv, float *out, int n);
void NormGrad(const float *grad, const float *norm, const float *inv,
              const float *gamma, float *dx, float *dg, float *db, int n);
void Classify(const float *logits, const float *labels, float *loss,
              float *pred, float *grad, int n);
void Activate(const float *input, float *out, float *arg, int side, int pool,
              int size);
void ActivationGrad(const float *grad, const float *arg, float *out, int side,
                    int pool, int size);
std::vector<int> Compact(const std::vector<int> &mask, int repeats, float &us);
void Unpack(const unsigned char *input, float *output, int n);
