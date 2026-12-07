#pragma once

#include <cublas_v2.h>

#include "utils.h"

struct ReferenceMatrices {
  std::vector<double> expected;
  std::vector<double> magnitude;
};

ReferenceMatrices ComputeReference(const InputMatrices& input,
                                   cublasHandle_t handle);

int RunUtility(int argc, char** argv);
