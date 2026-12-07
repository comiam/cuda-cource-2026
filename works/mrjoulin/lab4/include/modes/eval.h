/**
 * @file eval.h
 * @brief Network input scaling and prediction with a trained checkpoint.
 */

#ifndef LAB4_MODES_EVAL_H
#define LAB4_MODES_EVAL_H

#include <vector>

#include "utils/data_io.h"

namespace lab4 {

/** Rows per Forward call when a whole set is evaluated. */
constexpr int eval_chunk = 4096;

/** (x - mean) / scale for every input: what the network sees. */
std::vector<float> Normalize(const std::vector<float>& x, float mean,
                             float scale);

/** Network outputs for raw inputs x. */
std::vector<float> Predict(const Checkpoint& checkpoint,
                           const std::vector<float>& x);

}  // namespace lab4

#endif  // LAB4_MODES_EVAL_H
