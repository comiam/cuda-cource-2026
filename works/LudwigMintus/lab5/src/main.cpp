#include <unistd.h>

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "network.h"

namespace {

namespace fs = std::filesystem;
constexpr std::array<char, 8> checkpoint_magic{'C', 'I', 'F', 'A',
                                               'R', 'C', 'N', '1'};

struct Options {
  fs::path input;
  fs::path output;
  fs::path errors;
  std::string mode = "eval";
  Settings settings;
};

bool PositiveInt(const std::string& value, int& number) {
  const auto* end = value.data() + value.size();
  const auto parsed = std::from_chars(value.data(), end, number);
  return parsed.ec == std::errc{} && parsed.ptr == end && number > 0;
}

bool ReadOptions(int argc, char** argv, Options& options) {
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string flag = argv[i];
    const std::string value = argv[i + 1];
    if (flag == "--input") {
      options.input = value;
    } else if (flag == "--output") {
      options.output = value;
    } else if (flag == "--mode") {
      options.mode = value;
    } else if (flag == "--errors") {
      options.errors = value;
    } else if (flag == "--batch" &&
               PositiveInt(value, options.settings.batch)) {
      continue;
    } else if (flag == "--epochs" &&
               PositiveInt(value, options.settings.epochs)) {
      continue;
    } else {
      return false;
    }
  }
  return argc % 2 == 1 && !options.input.empty() && !options.output.empty() &&
         options.settings.batch <= 128 &&
         (options.mode == "eval" ||
          (options.mode == "train" && options.errors.empty()));
}

std::vector<Record> ReadCifar(const fs::path& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  const auto bytes = static_cast<std::streamoff>(file.tellg());
  const auto record_size = static_cast<std::streamoff>(sizeof(Record));
  if (bytes <= 0 || bytes % record_size ||
      bytes / record_size > std::numeric_limits<int>::max()) {
    throw std::invalid_argument("Invalid CIFAR-100 file " + path.string());
  }
  std::vector<Record> records(static_cast<std::size_t>(bytes / record_size));
  if (!file.seekg(0) ||
      !file.read(reinterpret_cast<char*>(records.data()), bytes)) {
    throw std::invalid_argument("Cannot read CIFAR-100 file " + path.string());
  }
  for (const Record& item : records) {
    if (item.coarse >= 20 || item.fine >= class_count) {
      throw std::invalid_argument("Invalid label in " + path.string());
    }
  }
  return records;
}

std::uint32_t Checksum(const std::vector<float>& weights) {
  const auto* bytes = reinterpret_cast<const unsigned char*>(weights.data());
  std::uint32_t hash = 2166136261u;
  for (std::size_t i = 0; i < weights.size() * sizeof(float); ++i) {
    hash = (hash ^ bytes[i]) * 16777619u;
  }
  return hash;
}

std::vector<float> ReadWeights(const fs::path& path) {
  std::ifstream file(path, std::ios::binary);
  std::array<char, checkpoint_magic.size()> magic;
  std::vector<float> weights(ParameterCount());
  std::uint32_t checksum = 0;
  if (!file.read(magic.data(), magic.size()) || magic != checkpoint_magic ||
      !file.read(reinterpret_cast<char*>(weights.data()),
                 weights.size() * sizeof(float)) ||
      !file.read(reinterpret_cast<char*>(&checksum), sizeof(checksum)) ||
      checksum != Checksum(weights) ||
      file.peek() != std::char_traits<char>::eof() || file.bad()) {
    throw std::invalid_argument("Invalid checkpoint " + path.string());
  }
  for (float value : weights) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument("Nonfinite checkpoint value");
    }
  }
  return weights;
}

bool SameFile(const fs::path& a, const fs::path& b) {
  std::error_code error;
  if (fs::equivalent(a, b, error)) {
    return true;
  }
  const auto left = fs::weakly_canonical(a, error);
  if (error) {
    return false;
  }
  const auto right = fs::weakly_canonical(b, error);
  return !error && left == right;
}

void CheckOutputPaths(const Options& options, const fs::path& checkpoint,
                      bool train) {
  if (SameFile(options.input, options.output) ||
      (!train && SameFile(checkpoint, options.output))) {
    throw std::runtime_error("Output aliases the input or checkpoint");
  }
  if (!options.errors.empty() && (SameFile(options.errors, options.input) ||
                                  SameFile(options.errors, checkpoint) ||
                                  SameFile(options.errors, options.output))) {
    throw std::runtime_error("Error list aliases another file");
  }
}

template <class Write>
void WriteFile(const fs::path& path, const Write& write) {
  std::string temporary = (path.parent_path() / ".lab5-XXXXXX").string();
  if (!mkdtemp(temporary.data())) {
    throw std::runtime_error("Cannot create a temporary output near " +
                             path.string());
  }
  const fs::path directory(temporary);
  const fs::path candidate = directory / "result";
  try {
    std::ofstream file(candidate, std::ios::binary);
    write(file);
    file.close();
    if (!file) {
      throw std::runtime_error("Cannot write output " + path.string());
    }
    fs::rename(candidate, path);
    fs::remove(directory);
  } catch (...) {
    std::error_code error;
    fs::remove_all(directory, error);
    throw;
  }
}

void SaveWeights(const fs::path& path, const std::vector<float>& weights) {
  for (float value : weights) {
    if (!std::isfinite(value)) {
      throw std::runtime_error("Training produced nonfinite parameters");
    }
  }
  WriteFile(path, [&](auto& file) {
    file.write(checkpoint_magic.data(), checkpoint_magic.size());
    file.write(reinterpret_cast<const char*>(weights.data()),
               weights.size() * sizeof(float));
    const auto checksum = Checksum(weights);
    file.write(reinterpret_cast<const char*>(&checksum), sizeof(checksum));
  });
}

void SaveIndices(const fs::path& path, const std::vector<int>& values) {
  WriteFile(path, [&](auto& file) {
    for (int value : values) {
      file << value << '\n';
    }
  });
}

void Run(const Options& options) {
  const bool train = options.mode == "train";
  const fs::path checkpoint = options.input.parent_path() / "model.ckpt";
  const auto data = ReadCifar(options.input);
  CheckOutputPaths(options, checkpoint, train);
  if (train) {
    SaveWeights(options.output, Train(data, options.settings));
    return;
  }
  const auto result =
      Evaluate(data, ReadWeights(checkpoint), options.settings.batch);
  SaveIndices(options.output, result.predictions);
  if (!options.errors.empty()) {
    SaveIndices(options.errors, result.errors.indices);
  }
  std::cout << "loss=" << result.loss << " accuracy="
            << 1.0 - static_cast<double>(result.errors.indices.size()) /
                         data.size()
            << " errors=" << result.errors.indices.size()
            << " scan_ms=" << result.errors.gpu_ms << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--help") {
    std::cout << "Usage: submission --input DATA.bin --output FILE [--mode "
                 "train|eval]\n"
              << "  [--batch N] [--epochs N] [--errors FILE]\n"
              << "Input: binary CIFAR-100 records (coarse, fine, R, G, B).\n"
              << "Train learns from fine labels and saves weights to "
                 "--output.\n"
              << "Eval (default) loads model.ckpt next to DATA.bin and writes "
                 "one class (0-99) per line.\n"
              << "--batch: 1-128 (default 32). --epochs: positive training "
                 "epoch count (automatic by default).\n"
              << "--errors: save zero-based error indices in eval.\n";
    return 0;
  }
  Options options;
  if (!ReadOptions(argc, argv, options)) {
    std::cerr << "Invalid arguments. See --help.\n";
    return 2;
  }
  try {
    Run(options);
  } catch (const std::invalid_argument& error) {
    std::cerr << error.what() << '\n';
    return 2;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
