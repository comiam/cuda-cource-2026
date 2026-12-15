#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "model.h"
#include "ops.h"

namespace lab5 {
namespace {
namespace fs = std::filesystem;
constexpr int record_size = 3074;
constexpr uint64_t magic = 0x35424c414e4e4341ULL;
struct InputError : std::runtime_error {
  using std::runtime_error::runtime_error;
};
struct Options {
  fs::path input, output;
  std::string mode = "eval";
  int epochs = 0, batch = 32;
  unsigned seed = 2026;
  float lr = 0.0f;
  bool fused = true, profile = false;
  bool help = false;
};
void Help() {
  std::cout << "submission [--mode train|eval] --input FILE --output FILE\n"
               "Training options: --epochs N --batch N --lr X --seed N "
               "--separate --profile\n";
}
int Integer(const std::string& s, int low, int high) {
  try {
    size_t end = 0;
    int v = std::stoi(s, &end);
    if (end == s.size() && v >= low && v <= high) return v;
  } catch (const std::exception&) {
  }
  throw InputError("invalid integer: " + s);
}
Options Parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    std::string key = argv[i];
    if (key == "--help" || key == "-h") {
      o.help = true;
      return o;
    }
    if (key == "--separate") {
      o.fused = false;
      continue;
    }
    if (key == "--profile") {
      o.profile = true;
      continue;
    }
    if (i + 1 >= argc) throw InputError("missing option value");
    std::string value = argv[++i];
    if (key == "--input")
      o.input = value;
    else if (key == "--output")
      o.output = value;
    else if (key == "--mode")
      o.mode = value;
    else if (key == "--epochs")
      o.epochs = Integer(value, 1, 10000);
    else if (key == "--batch")
      o.batch = Integer(value, 1, 64);
    else if (key == "--seed")
      o.seed = Integer(value, 0, 2147483647);
    else if (key == "--lr") {
      try {
        size_t end = 0;
        o.lr = std::stof(value, &end);
        if (end != value.size() || !std::isfinite(o.lr) || o.lr <= 0 ||
            o.lr > 1)
          throw InputError("invalid learning rate");
      } catch (const std::exception&) {
        throw InputError("invalid learning rate");
      }
    } else
      throw InputError("unknown option: " + key);
  }
  if (o.input.empty() || o.output.empty() ||
      (o.mode != "train" && o.mode != "eval"))
    throw InputError("required input/output or invalid mode");
  return o;
}
bool Aliases(const fs::path& a, const fs::path& b) {
  std::error_code ec;
  if (fs::equivalent(a, b, ec)) return true;
  auto first = fs::weakly_canonical(a, ec);
  if (ec) return false;
  auto second = fs::weakly_canonical(b, ec);
  return !ec && first == second;
}
struct Dataset {
  std::vector<unsigned char> bytes;
  int Size() const { return static_cast<int>(bytes.size() / record_size); }
  int Label(int i) const {
    return bytes[static_cast<size_t>(i) * record_size + 1];
  }
  explicit Dataset(const fs::path& path) {
    std::error_code ec;
    if (!fs::is_regular_file(path, ec))
      throw InputError("input is not a regular file");
    auto size = fs::file_size(path, ec);
    if (ec || !size || size % record_size || size > 3074ULL * 200000)
      throw InputError("invalid input size");
    bytes.resize(size);
    std::ifstream file(path, std::ios::binary);
    if (!file.read(reinterpret_cast<char*>(bytes.data()), bytes.size()))
      throw InputError("cannot read dataset");
    for (int i = 0; i < Size(); ++i) {
      if (bytes[static_cast<size_t>(i) * record_size] >= 20 || Label(i) >= 100)
        throw InputError("label out of range");
    }
  }
};
uint64_t Hash(const std::vector<float>& weights) {
  uint64_t hash = 14695981039346656037ULL;
  auto* ptr = reinterpret_cast<const unsigned char*>(weights.data());
  for (size_t i = 0; i < weights.size() * sizeof(float); ++i) {
    hash ^= ptr[i];
    hash *= 1099511628211ULL;
  }
  return hash;
}
std::vector<float> ReadWeights(const fs::path& path, size_t expected) {
  std::error_code ec;
  if (!fs::is_regular_file(path, ec) ||
      fs::file_size(path, ec) !=
          3 * sizeof(uint64_t) + expected * sizeof(float))
    throw InputError("invalid checkpoint size");
  std::ifstream file(path, std::ios::binary);
  std::array<uint64_t, 3> header{};
  std::vector<float> weights(expected);
  if (!file.read(reinterpret_cast<char*>(header.data()), sizeof(header)) ||
      header[0] != magic || header[1] != expected ||
      !file.read(reinterpret_cast<char*>(weights.data()),
                 weights.size() * sizeof(float)) ||
      header[2] != Hash(weights) ||
      !std::all_of(weights.begin(), weights.end(),
                   [](float v) { return std::isfinite(v); }))
    throw InputError("invalid checkpoint content");
  return weights;
}
void SaveWeights(const fs::path& path, const std::vector<float>& weights) {
  // Never modify an existing inode through a hard link or a symbolic link.
  std::error_code ec;
  if (fs::exists(path, ec) &&
      (!fs::is_regular_file(path, ec) || fs::is_symlink(path, ec) ||
       fs::hard_link_count(path, ec) != 1))
    throw std::runtime_error("output must be an ordinary unshared file");
  if (fs::is_symlink(path, ec)) throw std::runtime_error("output is a symlink");
  if (!std::all_of(weights.begin(), weights.end(),
                   [](float v) { return std::isfinite(v); }))
    throw std::runtime_error("nonfinite training weights");
  std::array<uint64_t, 3> header{magic, weights.size(), Hash(weights)};
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char*>(header.data()), sizeof(header));
  out.write(reinterpret_cast<const char*>(weights.data()),
            weights.size() * sizeof(float));
  out.close();
  if (!out) throw std::runtime_error("cannot write checkpoint");
}
using Clock = std::chrono::steady_clock;
double Milliseconds(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}
Metrics Pass(Model& model, const Dataset& data, const std::vector<int>& order,
             int batch, bool train, float lr, std::vector<int>* predictions,
             Profile* profile, double* prepare_ms, int* steps) {
  std::vector<float> x(batch * 3072);
  std::vector<int> labels(batch);
  Metrics total;
  for (size_t start = 0; start < order.size(); start += batch) {
    auto begin = Clock::now();
    int n = static_cast<int>(std::min<size_t>(batch, order.size() - start));
    for (int i = 0; i < n; ++i) {
      int id = order[start + i];
      labels[i] = data.Label(id);
      auto* pixels =
          data.bytes.data() + static_cast<size_t>(id) * record_size + 2;
      for (int j = 0; j < 3072; ++j)
        x[i * 3072 + j] = pixels[j] / 127.5f - 1.0f;
    }
    if (prepare_ms) *prepare_ms += Milliseconds(begin);
    Metrics m =
        model.Run(x.data(), labels.data(), n, train, lr, predictions, profile);
    if (!std::isfinite(m.loss)) throw std::runtime_error("nonfinite loss");
    total.loss += m.loss;
    total.correct += m.correct;
    if (steps) ++*steps;
  }
  return total;
}
void PrintMetrics(const char* name, Metrics m, size_t n) {
  if (n)
    std::cout << ' ' << name << "_loss=" << m.loss / n << ' ' << name
              << "_accuracy=" << static_cast<double>(m.correct) / n;
}
uint64_t SplitKey(int index, unsigned seed) {
  uint64_t z = static_cast<uint64_t>(index) + seed + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}
float EpochLearningRate(float peak, int epoch, int epochs, bool large) {
  if (!large) {
    return peak * (epoch < epochs * 2 / 3 ? 1.0f : 0.2f);
  }
  constexpr double pi = 3.14159265358979323846;
  const int warmup = std::min(3, epochs / 4);
  if (epoch < warmup) {
    return peak * (0.25f + 0.75f * (epoch + 1) / warmup);
  }
  const int decay_intervals = epochs - warmup - 1;
  if (decay_intervals <= 0) return peak;
  const double progress = static_cast<double>(epoch - warmup) / decay_intervals;
  return static_cast<float>(peak *
                            (0.1 + 0.45 * (1 + std::cos(pi * progress))));
}

void Train(const Options& o, const Dataset& data, Model& model) {
  std::mt19937 rng(o.seed);
  std::vector<int> train, val;
  std::array<std::vector<int>, 100> by_class;
  for (int i = 0; i < data.Size(); ++i) by_class[data.Label(i)].push_back(i);
  for (auto& group : by_class) {
    std::sort(group.begin(), group.end(), [&](int a, int b) {
      return SplitKey(a, o.seed) < SplitKey(b, o.seed);
    });
    size_t count = group.size() / 10;
    val.insert(val.end(), group.begin(), group.begin() + count);
    train.insert(train.end(), group.begin() + count, group.end());
  }
  const bool large = data.Size() > 4096;
  const float peak_lr = o.lr > 0 ? o.lr : (large ? 0.003f : 0.025f);
  int batches = static_cast<int>((train.size() + o.batch - 1) / o.batch);
  const int default_epochs =
      large ? 30 : std::max(8, std::min(80, 640 / batches));
  const int epochs = o.epochs ? o.epochs : default_epochs;
  std::cout << "seed=" << o.seed << " batch=" << o.batch << " lr=" << peak_lr
            << " epochs=" << epochs << " train=" << train.size()
            << " validation=" << val.size() << " fused=" << o.fused << '\n';
  auto start = Clock::now();
  Profile profile;
  double prepare_ms = 0;
  int steps = 0;
  int best_epoch = 0;
  Metrics best_validation;
  std::vector<float> best_weights;
  for (int epoch = 0; epoch < epochs; ++epoch) {
    std::shuffle(train.begin(), train.end(), rng);
    const float lr = EpochLearningRate(peak_lr, epoch, epochs, large);
    Metrics m = Pass(model, data, train, o.batch, true, lr, nullptr,
                     o.profile ? &profile : nullptr, &prepare_ms, &steps);
    // Exact validation on held-out images, no parameter updates.
    Metrics v = Pass(model, data, val, o.batch, false, 0, nullptr, nullptr,
                     nullptr, nullptr);
    if (large && !val.empty() &&
        (best_epoch == 0 || v.correct > best_validation.correct ||
         (v.correct == best_validation.correct &&
          v.loss < best_validation.loss))) {
      best_epoch = epoch + 1;
      best_validation = v;
      best_weights = model.Weights();
    }
    std::cout << "epoch=" << epoch + 1 << " lr=" << lr;
    PrintMetrics("train", m, train.size());
    PrintMetrics("val", v, val.size());
    std::cout << std::endl;
  }
  std::cout << "training_ms=" << Milliseconds(start) << " steps=" << steps
            << '\n';
  if (o.profile) {
    std::cout << "prepare_ms=" << prepare_ms << " transfer_ms=" << profile.ms[0]
              << " forward_ms=" << profile.ms[1]
              << " backward_ms=" << profile.ms[2]
              << " update_ms=" << profile.ms[3]
              << " buffers_bytes=" << profile.peak_device_bytes << '\n';
  }
  std::cout << "checkpoint_epoch=" << (best_epoch ? best_epoch : epochs);
  if (best_epoch) PrintMetrics("val", best_validation, val.size());
  std::cout << '\n';
  SaveWeights(o.output, best_epoch ? best_weights : model.Weights());
}
void Evaluate(const Options& o, const Dataset& data, Model& model) {
  std::vector<int> order(data.Size()), predictions;
  std::iota(order.begin(), order.end(), 0);
  Metrics m = Pass(model, data, order, o.batch, false, 0, &predictions, nullptr,
                   nullptr, nullptr);
  std::vector<int> mask(data.Size());
  for (int i = 0; i < data.Size(); ++i)
    mask[i] = predictions[i] != data.Label(i);
  auto errors = CompactErrors(mask);
  std::cout << "test_count=" << data.Size() << " errors=" << errors.size();
  PrintMetrics("test", m, data.Size());
  std::cout << '\n';
  std::ofstream output(o.output, std::ios::trunc);
  for (int p : predictions) output << p << '\n';
  output.close();
  if (!output) throw std::runtime_error("cannot write predictions");
}
int Run(int argc, char** argv) {
  Options o = Parse(argc, argv);
  if (o.help) {
    Help();
    return 0;
  }
  if (Aliases(o.input, o.output) ||
      (o.mode == "eval" &&
       Aliases(o.input.parent_path() / "model.ckpt", o.output)))
    throw std::runtime_error("output aliases input or checkpoint");
  Dataset data(o.input);
  // Validate checkpoint before CUDA initialization, including on machines
  // without GPU.
  std::vector<float> weights;
  if (o.mode == "eval") {
    constexpr size_t params = 16 * 3 * 9 + 16 + 32 * 16 * 25 + 32 +
                              48 * 32 * 9 + 48 + 48 * 48 * 9 + 48 +
                              32 * 48 * 9 + 32 + 128 * 512 + 128 + 2 * 128 +
                              64 * 128 + 64 + 100 * 64 + 100;
    weights = ReadWeights(o.input.parent_path() / "model.ckpt", params);
  }
  Model model(o.batch, o.seed, o.fused);
  if (o.mode == "train")
    Train(o, data, model);
  else {
    model.SetWeights(weights);
    Evaluate(o, data, model);
  }
  return 0;
}
}  // namespace
}  // namespace lab5
int main(int argc, char** argv) {
  try {
    return lab5::Run(argc, argv);
  } catch (const lab5::InputError& e) {
    std::cerr << e.what() << '\n';
    return 2;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
