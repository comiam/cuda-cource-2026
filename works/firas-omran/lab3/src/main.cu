#include <exception>
#include <iostream>
#include <string_view>

#include "image.h"
#include "sobel.h"

namespace {

constexpr char kUsage[] =
    "Usage: submission --input <8-bit RGB or grayscale PNG without "
    "transparency>"
    " --output <8-bit grayscale PNG> [--mode global|shared]\n"
    "Default mode: global\n";

struct Options {
  const char* input{};
  const char* output{};
  Filter filter = Filter::kGlobal;
};

bool ParseOptions(int argc, char** argv, Options& options) {
  bool has_mode = false;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string_view flag = argv[i];
    const std::string_view value = argv[i + 1];
    if (flag == "--input" && options.input == nullptr && !value.empty()) {
      options.input = argv[i + 1];
    } else if (flag == "--output" && options.output == nullptr &&
               !value.empty()) {
      options.output = argv[i + 1];
    } else if (flag == "--mode" && !has_mode &&
               (value == "global" || value == "shared")) {
      has_mode = true;
      options.filter =
          value == "global" ? Filter::kGlobal : Filter::kSharedRows;
    } else {
      return false;
    }
  }
  return argc % 2 == 1 && options.input != nullptr && options.output != nullptr;
}

void FilterImage(Image& image, Filter filter) {
  const DeviceImage input(image.pixels.size());
  const DeviceImage output(image.pixels.size());
  input.Upload(image.pixels.data());
  LaunchSobel(input, output, image.width, image.height, filter, dim3(16, 16));
  output.Download(image.pixels.data());
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    std::cout << kUsage;
    return 0;
  }
  Options options;
  if (!ParseOptions(argc, argv, options)) {
    std::cerr << kUsage;
    return 2;
  }

  Image image;
  try {
    image = ReadGrayPng(options.input);
  } catch (const std::exception& error) {
    std::cerr << "Input: " << error.what() << '\n';
    return 2;
  }
  try {
    FilterImage(image, options.filter);
    WriteGrayPng(options.output, image);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
