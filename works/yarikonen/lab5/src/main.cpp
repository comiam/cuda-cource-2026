#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>

#include "data.h"
#include "network.h"
#include "ops.h"

namespace {
int Integer(const std::string &s) {
  std::istringstream input(s);
  int value;
  if (!(input >> value) || !input.eof() || value < 0) {
    throw std::invalid_argument("Expected integer");
  }
  return value;
}
void SetOption(Options &o, const std::string &key, const std::string &value) {
  if (key == "--input") {
    o.input = value;
  } else if (key == "--output") {
    o.output = value;
  } else if (key == "--history") {
    o.history = value;
  } else if (key == "--mode") {
    o.mode = value;
  } else if (key == "--batch") {
    o.batch = Integer(value);
  } else if (key == "--seed") {
    o.seed = Integer(value);
  } else if (key == "--epochs") {
    o.epochs = Integer(value);
  } else if (key == "--lr") {
    std::istringstream input(value);
    if (!(input >> o.lr) || !input.eof() || !std::isfinite(o.lr) || o.lr <= 0) {
      throw std::invalid_argument("Bad lr");
    }
  } else {
    throw std::invalid_argument("Unknown option: " + key);
  }
}
Options Parse(int argc, char **argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    std::string key = argv[i];
    if (key == "--no-shuffle") {
      o.shuffle = false;
    } else if (key == "--cpu-input") {
      o.cpu = true;
    } else {
      if (++i == argc || std::string(argv[i]).find("--") == 0) {
        throw std::invalid_argument("Missing value");
      }
      SetOption(o, key, argv[i]);
    }
  }
  if (o.input.empty() || o.output.empty() ||
      (o.mode != "train" && o.mode != "eval") || o.batch < 1 || o.batch > 256 ||
      o.epochs < 1) {
    throw std::invalid_argument("Invalid options");
  }
  return o;
}

struct Batch {
  std::vector<unsigned char> h_rgb;
  std::vector<float> h_x, h_y, h_loss, h_pred;
  unsigned char *d_rgb = nullptr;
  explicit Batch(int n)
      : h_rgb(n * pixels), h_x(n * pixels), h_y(n), h_loss(n), h_pred(n) {
    Check(cudaMalloc(&d_rgb, h_rgb.size()));
  }
  ~Batch() { cudaFree(d_rgb); }

  void Upload(Net &net, const std::vector<Image> &data, const int *order, int n,
              bool cpu) {
    for (int i = 0; i < n; ++i) {
      const Image &image = data[order[i]];
      h_y[i] = image.label;
      std::memcpy(h_rgb.data() + i * pixels, image.rgb, pixels);
    }
    if (cpu) {
      for (int i = 0; i < n * pixels; ++i) {
        h_x[i] = (h_rgb[i] - 127.5f) / 127.5f;
      }
      Check(cudaMemcpy(net.d_x.data, h_x.data(), n * pixels * sizeof(float),
                       cudaMemcpyHostToDevice));
    } else {
      Check(
          cudaMemcpy(d_rgb, h_rgb.data(), n * pixels, cudaMemcpyHostToDevice));
      Unpack(d_rgb, net.d_x.data, n);
    }
  }
  void Metrics(Net &net, int n) {
    Check(cudaMemcpy(net.d_y.data, h_y.data(), n * sizeof(float),
                     cudaMemcpyHostToDevice));
    net.Loss(n);
    Check(cudaMemcpy(h_loss.data(), net.d_loss.data, n * sizeof(float),
                     cudaMemcpyDeviceToHost));
    Check(cudaMemcpy(h_pred.data(), net.d_pred.data, n * sizeof(float),
                     cudaMemcpyDeviceToHost));
  }
};

struct Stats {
  double loss = 0;
  int hits = 0;
  void Print(int n) const {
    std::cout << " loss=" << loss / n << " accuracy=" << double(hits) / n
              << '\n';
  }
};

void Epoch(Net &net, const Options &o, const std::vector<Image> &data,
           Batch &batch, const std::vector<int> &order,
           std::vector<int> &predictions, std::vector<int> &mask, Stats &stats,
           int &step) {
  int size = static_cast<int>(data.size());
  for (int i = 0; i < size; i += o.batch) {
    int n = std::min(size - i, o.batch);
    batch.Upload(net, data, order.data() + i, n, o.cpu);
    net.Forward(n);
    batch.Metrics(net, n);
    if (o.mode == "train") {
      net.Backward(n);
      net.Update(++step, o.lr);
    }
    for (int j = 0; j < n; ++j) {
      predictions[i + j] = static_cast<int>(batch.h_pred[j]);
      mask[i + j] = predictions[i + j] != batch.h_y[j];
      stats.loss += batch.h_loss[j];
      stats.hits += 1 - mask[i + j];
    }
  }
}

void Run(Net &net, const Options &o, const std::vector<Image> &data) {
  int size = static_cast<int>(data.size());
  Batch batch(std::min(size, o.batch));
  std::vector<int> order(size), predictions(size), mask(size);
  std::iota(order.begin(), order.end(), 0);
  bool train = o.mode == "train";
  std::mt19937 gen(o.seed);
  std::filesystem::path history(o.history);
  std::ofstream indices;
  if (!o.history.empty()) {
    if (!train || !std::filesystem::create_directory(history)) {
      throw std::invalid_argument("Expected a new history directory for train");
    }
    indices.exceptions(std::ios::failbit | std::ios::badbit);
    indices.open(history / "order.bin", std::ios::binary);
  }
  int step = 0;
  for (int epoch = 0; epoch < (train ? o.epochs : 1); ++epoch) {
    auto start = std::chrono::steady_clock::now();
    if (train && o.shuffle) {
      std::shuffle(order.begin(), order.end(), gen);
    }
    Stats stats;
    Epoch(net, o, data, batch, order, predictions, mask, stats, step);
    Check(cudaDeviceSynchronize());
    double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    std::cout << "epoch=" << epoch + 1 << " steps=" << step
              << " seconds=" << seconds;
    stats.Print(size);
    if (indices.is_open()) {
      indices.write(reinterpret_cast<const char *>(order.data()),
                    size * sizeof(int));
      Save((history / (std::to_string(epoch + 1) + ".ckpt")).string(), net);
    }
  }
  if (indices.is_open()) {
    indices.close();
  }
  if (train) {
    Save(o.output, net);
  } else {
    float us;
    auto errors = Compact(mask, 100, us);
    std::cout << "errors=" << errors.size() << " scan_us=" << us << '\n';
    Write(o.output, predictions);
  }
}
}  // namespace

int main(int argc, char **argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "--help") {
      std::cout << "submission --input CIFAR100.bin --output FILE [--mode "
                   "train|eval]\n"
                   "train: fine labels -> checkpoint. eval (default): "
                   "model.ckpt next to input -> class 0-99 per line.\n"
                   "Records: coarse, fine, 3072 RGB bytes in planes. --batch "
                   "64 (1..256) --epochs 20 --seed 42 "
                   "--lr 0.001 --no-shuffle --history NEW_DIR (train only) "
                   "--cpu-input "
                   "(normalize on CPU)\n";
      return 0;
    }
    Options o = Parse(argc, argv);
    auto data = ReadImages(o.input);
    auto model =
        (std::filesystem::path(o.input).parent_path() / "model.ckpt").string();
    ValidatePaths(o, model);
    Net net;
    net.Init(std::min(o.batch, static_cast<int>(data.size())), o.seed);
    if (o.mode == "eval") {
      Load(model, net);
    }
    Run(net, o, data);
    return 0;
  } catch (const std::invalid_argument &e) {
    std::cerr << e.what() << '\n';
    return 2;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
