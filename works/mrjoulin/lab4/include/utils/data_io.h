/**
 * @file data_io.h
 * @brief Text files: training points, inputs, predictions and checkpoints.
 */

#ifndef LAB4_UTILS_DATA_IO_H
#define LAB4_UTILS_DATA_IO_H

#include <string>
#include <vector>

namespace lab4 {

struct Points {
  std::vector<float> x;
  std::vector<float> y;
};

/**
 * Trained model. The network sees (x - x_mean) / x_scale; the statistics
 * come from the training inputs.
 */
struct Checkpoint {
  float x_mean = 0.0f;
  float x_scale = 1.0f;
  std::vector<float> params;
};

/** One "x y" pair per line, blank lines skipped. Throws InputError. */
Points ReadPoints(const std::string& path);

/**
 * One x per line; a second column (a label) is allowed and ignored. Throws
 * InputError.
 */
std::vector<float> ReadInputs(const std::string& path);

/** One value per line, no header. Throws RuntimeFailure. */
void WritePredictions(const std::string& path,
                      const std::vector<float>& values);

/** Throws RuntimeFailure when the file cannot be written. */
void SaveCheckpoint(const std::string& path, const Checkpoint& checkpoint);

/** Throws InputError when the file is missing, empty or malformed. */
Checkpoint LoadCheckpoint(const std::string& path);

}  // namespace lab4

#endif  // LAB4_UTILS_DATA_IO_H
