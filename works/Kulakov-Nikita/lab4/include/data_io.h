#ifndef LAB4_DATA_IO_H
#define LAB4_DATA_IO_H

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace lab4 {

struct DataSet {
  std::vector<float> x;
  std::vector<float> y;
};

DataSet ReadPairs(const std::filesystem::path &path);
std::vector<float> ReadValues(const std::filesystem::path &path);
void WriteValues(const std::filesystem::path &path,
                 const std::vector<float> &values);
void SaveCheckpoint(const std::filesystem::path &path,
                    const std::vector<float> &parameters, std::uint32_t seed);
std::vector<float> LoadCheckpoint(const std::filesystem::path &path);

}  // namespace lab4

#endif  // LAB4_DATA_IO_H
