#include "data.h"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>

#include "network.h"

namespace fs = std::filesystem;
static_assert(sizeof(Image) == 3074);

std::vector<Image> ReadImages(const std::string &path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  std::streamoff bytes = in.tellg();
  if (bytes <= 0 || bytes % sizeof(Image) != 0) {
    throw std::invalid_argument("Invalid CIFAR-100 file");
  }
  std::vector<Image> data(bytes / sizeof(Image));
  in.seekg(0);
  if (!in.read(reinterpret_cast<char *>(data.data()), bytes)) {
    throw std::invalid_argument("Cannot read input");
  }
  for (const Image &image : data) {
    if (image.coarse >= 20 || image.label >= classes) {
      throw std::invalid_argument("Invalid label");
    }
  }
  return data;
}

void ValidatePaths(const Options &o, const std::string &model) {
  if (fs::is_symlink(o.output)) {
    throw std::runtime_error("Output is a symlink");
  }
  if (!fs::exists(o.output)) {
    return;
  }
  if (!fs::is_regular_file(o.output) || fs::hard_link_count(o.output) > 1 ||
      fs::equivalent(o.input, o.output) ||
      (o.mode == "eval" && fs::exists(model) &&
       fs::equivalent(model, o.output))) {
    throw std::runtime_error("Unsafe output path");
  }
}

namespace {
uint32_t Checksum(const std::vector<float> &values) {
  auto bytes = reinterpret_cast<const unsigned char *>(values.data());
  uint32_t hash = 2166136261u;
  for (size_t i = 0; i < values.size() * sizeof(float); ++i) {
    hash = (hash ^ bytes[i]) * 16777619u;
  }
  return hash;
}
}  // namespace

void Save(const std::string &path, const Net &net) {
  std::vector<float> weights(net.count);
  int bytes = net.count * sizeof(float);
  Check(cudaMemcpy(weights.data(), net.d_weights.data, bytes,
                   cudaMemcpyDeviceToHost));
  for (float v : weights) {
    if (!std::isfinite(v)) {
      throw std::runtime_error("Non-finite weights");
    }
  }
  std::ofstream out(path, std::ios::binary);
  uint32_t hash = Checksum(weights);
  out.write("CNN5", 4);
  out.write(reinterpret_cast<const char *>(&hash), 4);
  out.write(reinterpret_cast<const char *>(weights.data()), bytes);
  out.close();
  if (!out) {
    throw std::runtime_error("Checkpoint write failed");
  }
}

void Load(const std::string &path, Net &net) {
  std::ifstream in(path, std::ios::binary);
  char magic[4];
  uint32_t hash;
  int bytes = net.count * sizeof(float);
  std::vector<float> weights(net.count);
  if (!in.read(magic, 4) || std::string(magic, 4) != "CNN5" ||
      !in.read(reinterpret_cast<char *>(&hash), 4) ||
      !in.read(reinterpret_cast<char *>(weights.data()), bytes) ||
      in.peek() != EOF || hash != Checksum(weights)) {
    throw std::invalid_argument("Invalid model.ckpt");
  }
  for (float v : weights) {
    if (!std::isfinite(v)) {
      throw std::invalid_argument("Invalid weights");
    }
  }
  Check(cudaMemcpy(net.d_weights.data, weights.data(), bytes,
                   cudaMemcpyHostToDevice));
}

void Write(const std::string &path, const std::vector<int> &predictions) {
  std::ofstream out(path);
  for (int label : predictions) {
    out << label << '\n';
  }
  out.close();
  if (!out) {
    throw std::runtime_error("Prediction write failed");
  }
}
