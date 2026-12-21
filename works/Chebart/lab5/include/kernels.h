#pragma once

#include <cuda_runtime.h>

#include "batch.h"

constexpr int ROW_BLOCK_SIZE = 128;

__global__ void ReluForward(float* d_values, int n);
__global__ void ReluBackward(const float* d_values, float* d_gradients, int n);
__global__ void SgdUpdate(float* d_parameters, const float* d_gradients, int n,
                          float learning_rate);

__global__ void LayerNormForward(const float* d_inputs, const float* d_gamma,
                                 const float* d_beta, float* d_normalized,
                                 float* d_inverse_stddev, float* d_outputs,
                                 int features);
__global__ void LayerNormBackward(const float* d_gradients,
                                  const float* d_normalized,
                                  const float* d_inverse_stddev,
                                  const float* d_gamma,
                                  float* d_input_gradients, int features);
__global__ void LayerNormParameterGradients(const float* d_gradients,
                                            const float* d_normalized,
                                            float* d_gamma_gradients,
                                            float* d_beta_gradients,
                                            int batch_size, int features,
                                            bool accumulate = false);
__global__ void SoftmaxCrossEntropy(const float* d_logits, const int* d_labels,
                                    float* d_probabilities,
                                    float* d_logit_gradients,
                                    int* d_predictions, int* d_error_mask,
                                    BatchMetrics* d_metrics,
                                    int effective_size);
