#include <getopt.h>

#include <iostream>
#include <string>
#include <vector>

#include "kernel.cuh"
#include "stb_wrapper.h"

enum ExitCode { EXIT_OK = 0, EXIT_RUNTIME_ERR = 1, EXIT_BAD_ARGS = 2 };

struct Config {
  std::string input_path;
  std::string output_path;
  std::string work_mode = "global";
};

struct Image {
  int width = 0;
  int height = 0;
  int channels = 0;
  std::vector<unsigned char> image;

  Image() = default;

  Image(int width, int height, int channels, std::vector<unsigned char> image) {
    this->width = width;
    this->height = height;
    this->channels = channels;
    this->image = image;
  }
};

std::vector<unsigned char> ToGrayCast(unsigned char *arr, int w, int h, int c) {
  size_t pixels = static_cast<size_t>(w) * h;
  std::vector<unsigned char> out(pixels);

  for (size_t i = 0; i < pixels; i++) {
    if (c == 1) {
      out[i] = arr[i];
    } else {
      int r = arr[i * 3];
      int g = arr[i * 3 + 1];
      int b = arr[i * 3 + 2];
      out[i] = (299 * r + 587 * g + 114 * b + 500) / 1000;
    }
  }

  return out;
}

bool GetData(const std::string &path, Image &img) {
  unsigned char *arr =
      stbi_load(path.c_str(), &img.width, &img.height, &img.channels, 0);

  if (arr == nullptr) {
    std::cerr << "Error: cannot open input file '" << path << "'\n";
    return false;
  }

  if (img.channels != 1 && img.channels != 3) {
    std::cerr << "Error: bad image '" << path << "'\n";
    stbi_image_free(arr);
    return false;
  }

  img.image = ToGrayCast(arr, img.width, img.height, img.channels);
  img.channels = 1;
  stbi_image_free(arr);
  return true;
}

bool SaveData(const std::string &path, const Image &img) {
  if (stbi_write_png(path.c_str(), img.width, img.height, 1, img.image.data(),
                     img.width) == 0) {
    std::cerr << "Error: write failed\n";
    return false;
  }

  return true;
}

void PrintHelp(const char *program_name) {
  std::cout
      << "Usage: " << program_name
      << " --input <file> --output <file> [--mode global|shared]\n"
      << "       " << program_name << " --help\n"
      << "\n"
      << "Input: 8-bit RGB or grayscale PNG without transparency.\n"
      << "Output: 8-bit grayscale PNG of the same size without transparency.\n"
      << "Modes: global (default), shared.\n"
      << "Exit codes: 0 - success, 1 - runtime or write error, "
         "2 - invalid arguments or input.\n";
}
bool ValidateConfig(const Config &config) {
  if (config.input_path.empty() || config.output_path.empty()) {
    std::cerr << "Error: both --input and --output are required\n";
    return false;
  }

  if (config.work_mode != "global" && config.work_mode != "shared") {
    std::cerr << "Error: mode must be 'global' or 'shared'\n";
    return false;
  }

  return true;
}

int ParseCommandLine(int argc, char *argv[], Config &config) {
  static const struct option long_options[] = {
      {"input", required_argument, nullptr, 'i'},
      {"output", required_argument, nullptr, 'o'},
      {"mode", required_argument, nullptr, 'm'},
      {"help", no_argument, nullptr, 'h'},
      {nullptr, 0, nullptr, 0}};

  opterr = 0;
  optind = 1;
  int opt;

  while ((opt = getopt_long(argc, argv, "i:o:m:h", long_options, nullptr)) !=
         -1) {
    switch (opt) {
      case 'i':
        config.input_path = optarg;
        break;
      case 'o':
        config.output_path = optarg;
        break;
      case 'm':
        config.work_mode = optarg;
        break;
      case 'h':
        PrintHelp(argv[0]);
        return 0;
      default:
        std::cerr << "Error: invalid command-line argument\n";
        return 2;
    }
  }
  if (optind < argc) {
    std::cerr << "Error: unexpected positional argument\n";
    return 2;
  }
  return ValidateConfig(config) ? 1 : 2;
}

void ExecuteKernels(const Config &config, unsigned char *d_img,
                    unsigned char *h_out_img, unsigned char *d_out_img,
                    int width, int height) {
  dim3 block, grid;
  size_t pixels = static_cast<size_t>(width) * height;
  size_t bytes = pixels * sizeof(unsigned char);

  if (config.work_mode == "shared") {
    block = dim3(32, 8);
    grid = dim3((width + 32 - 1) / 32, (height + 16 - 1) / 16);
  } else {
    block = dim3(32, 8);
    grid = dim3((width + 32 - 1) / 32, (height + 8 - 1) / 8);
  }
  size_t shared = (block.x + 2) * (2 * block.y + 2) * sizeof(unsigned char);

  if (config.work_mode == "shared") {
    SobelSharedOptimized<32, 8>
        <<<grid, block, shared>>>(d_img, d_out_img, width, height);
    Check(cudaGetLastError());
    Check(cudaMemcpy(h_out_img, d_out_img, bytes, cudaMemcpyDeviceToHost));
  } else {
    SobelGlobal<<<grid, block>>>(d_img, d_out_img, width, height);
    Check(cudaGetLastError());
    Check(cudaMemcpy(h_out_img, d_out_img, bytes, cudaMemcpyDeviceToHost));
  }
  Check(cudaDeviceSynchronize());
}

int main(int argc, char *argv[]) {
  Config config;
  int parse_result = ParseCommandLine(argc, argv, config);

  if (parse_result == 0) {
    return EXIT_OK;
  }

  if (parse_result == 2) {
    return EXIT_BAD_ARGS;
  }

  Image img;

  if (!GetData(config.input_path, img)) {
    return EXIT_BAD_ARGS;
  }

  size_t bytes = static_cast<size_t>(img.width) * img.height;
  Image out_img(img.width, img.height, 1, std::vector<unsigned char>(bytes));

  unsigned char *d_img = nullptr;
  unsigned char *d_out_img = nullptr;

  Check(cudaMalloc(&d_img, bytes));
  Check(cudaMalloc(&d_out_img, bytes));

  Check(cudaMemcpy(d_img, img.image.data(), bytes, cudaMemcpyHostToDevice));

  ExecuteKernels(config, d_img, out_img.image.data(), d_out_img, img.width,
                 img.height);

  Check(cudaFree(d_img));
  Check(cudaFree(d_out_img));

  bool is_saved = SaveData(config.output_path, out_img);

  return is_saved ? EXIT_OK : EXIT_RUNTIME_ERR;
}
