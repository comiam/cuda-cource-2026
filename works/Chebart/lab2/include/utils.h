#pragma once

#include <iosfwd>
#include <string>
#include <vector>

#include "kernels.h"

struct Options {
  std::string input;
  std::string output;
  std::string mode = "tiled";
  std::string experiments;
};

struct InputMatrices {
  MatmulShape shape{};
  std::vector<float> h_a;
  std::vector<float> h_b;
};

struct Experiment {
  int tile;
  int warmups;
  int repeats;
};

struct RunTimes {
  float h2d;
  float compute;
  float d2h;
  double total;
};

// Аргументы командной строки.
Options ParseOptions(int argc, char** argv);

void PrintHelp();

// Входы, результаты и настройки замеров.
InputMatrices ReadInput(const std::string& path);

void WriteInput(const std::string& path, const InputMatrices& input);

void WriteInput(std::ostream& out, const InputMatrices& input);

void WriteResult(std::ostream& out, MatmulShape shape,
                 const std::vector<float>& h_c);

void WriteOutput(const std::string& path, MatmulShape shape,
                 const std::vector<float>& h_c);

std::vector<Experiment> ReadExperiments(const std::string& path);

// Проверка статусов CUDA.
void CheckCuda(cudaError_t status, const char* operation);

int ReportCudaStatus(cudaError_t status, const char* operation);

// Измерения и статистика.
float ElapsedTime(cudaEvent_t start, cudaEvent_t end);

double Median(std::vector<double> samples);

void PrintStatistics(const char* mode, const Experiment& experiment,
                     MatmulShape shape, const std::vector<RunTimes>& samples,
                     double max_difference);
