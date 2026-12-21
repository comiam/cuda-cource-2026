#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

#include "app.h"

namespace {

void Help() {
  std::cout << "submission --input FILE --output FILE [--mode train|eval]\n"
               "train: x y per line -> checkpoint. Options: --epochs 2000 "
               "--batch 64 --lr 0.03 --seed 42\n"
               "--sync-loss: copy loss after each update for profiling.\n"
               "eval (default): x per line -> one prediction per line. "
               "Reads model.ckpt next to the input.\n"
               "--help: print this message.\n";
}

int Integer(const std::string &value) {
  std::istringstream in(value);
  int number;
  if (!(in >> number) || !in.eof() || number < 0) {
    throw std::invalid_argument("Invalid integer: " + value);
  }
  return number;
}

void SetOption(Options &o, const std::string &key, const std::string &value) {
  if (key == "--input") {
    o.input = value;
  } else if (key == "--output") {
    o.output = value;
  } else if (key == "--mode") {
    o.mode = value;
  } else if (key == "--batch") {
    o.batch = Integer(value);
  } else if (key == "--epochs") {
    o.epochs = Integer(value);
  } else if (key == "--seed") {
    o.seed = Integer(value);
  } else if (key == "--lr") {
    std::istringstream in(value);
    if (!(in >> o.lr) || !in.eof() || !std::isfinite(o.lr) || o.lr <= 0) {
      throw std::invalid_argument("Invalid learning rate");
    }
  } else {
    throw std::invalid_argument("Unknown option: " + key);
  }
}

Options Parse(int argc, char **argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    std::string key = argv[i];
    if (key == "--sync-loss") {
      o.sync_loss = true;
    } else {
      if (++i == argc || std::string(argv[i]).find("--") == 0) {
        throw std::invalid_argument("Missing value: " + key);
      }
      SetOption(o, key, argv[i]);
    }
  }
  // The y grid has at most 65535 blocks, with 8 examples per block.
  if (o.input.empty() || o.output.empty() ||
      (o.mode != "train" && o.mode != "eval") || o.batch < 1 ||
      o.batch > 65535 * 8 || o.epochs < 1) {
    throw std::invalid_argument("Invalid arguments, see --help");
  }
  return o;
}

Data ReadData(const Options &o) {
  std::ifstream in(o.input);
  Data data;
  std::string line;
  while (std::getline(in, line)) {
    if (line.find_first_not_of(" \t\r") == std::string::npos) {
      continue;
    }
    std::istringstream row(line);
    float x, y;
    std::string extra;
    if (!(row >> x) || !std::isfinite(x)) {
      throw std::invalid_argument("Invalid input x");
    }
    data.h_x.push_back(x);
    if (o.mode == "train") {
      if (!(row >> y) || !std::isfinite(y)) {
        throw std::invalid_argument("Invalid input y");
      }
      data.h_y.push_back(y);
    }
    if (row >> extra) {
      throw std::invalid_argument("Extra input column");
    }
  }
  if (in.bad() || data.h_x.empty()) {
    throw std::invalid_argument("Cannot read input or empty file");
  }
  return data;
}

void Write(const std::string &path, const std::vector<float> &h_values) {
  for (float v : h_values) {
    if (!std::isfinite(v)) {
      throw std::runtime_error("Non-finite result");
    }
  }
  std::ofstream out(path);
  out << std::setprecision(9);
  for (float v : h_values) {
    out << v << '\n';
  }
  out.close();
  if (!out) {
    throw std::runtime_error("Failed to write " + path);
  }
}

void Save(const std::string &path, const Parameters &p) {
  std::vector<float> h_values(3 * hidden_size + 1);
  int offset = 0;
  for (const float *d_ptr :
       {p.d_w1.data, p.d_b1.data, p.d_w2.data, p.d_b2.data}) {
    int count = d_ptr == p.d_b2.data ? 1 : hidden_size;
    CudaCheck(cudaMemcpy(h_values.data() + offset, d_ptr, count * sizeof(float),
                         cudaMemcpyDeviceToHost),
              "save weights");
    offset += count;
  }
  Write(path, h_values);
}

void Load(const Options &o, Parameters &p) {
  auto path = std::filesystem::path(o.input).parent_path() / "model.ckpt";
  std::ifstream in(path);
  std::string extra;
  for (float *d_ptr : {p.d_w1.data, p.d_b1.data, p.d_w2.data, p.d_b2.data}) {
    int count = d_ptr == p.d_b2.data ? 1 : hidden_size;
    float h_values[hidden_size];
    for (int i = 0; i < count; ++i) {
      if (!(in >> h_values[i]) || !std::isfinite(h_values[i])) {
        throw std::invalid_argument("Missing or invalid model.ckpt");
      }
    }
    CudaCheck(cudaMemcpy(d_ptr, h_values, count * sizeof(float),
                         cudaMemcpyHostToDevice),
              "load weights");
  }
  if (in >> extra) {
    throw std::invalid_argument("Extra checkpoint data");
  }
}

}  // namespace

int main(int argc, char **argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "--help") {
      Help();
      return 0;
    }
    Options options = Parse(argc, argv);
    Data data = ReadData(options);
    Parameters params;
    TanhLayer layer;
    layer.Init();
    if (options.mode == "train") {
      Train(options, data, params, layer);
      Save(options.output, params);
    } else {
      Load(options, params);
      Write(options.output, Predict(data, params, layer));
    }
    return 0;
  } catch (const std::invalid_argument &e) {
    std::cerr << e.what() << '\n';
    return 2;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
