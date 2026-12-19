#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "sobel.h"

#ifndef LAB3_X
#define LAB3_X 16
#define LAB3_Y 8
#define LAB3_BASE 0
#endif

namespace {

using Byte = unsigned char;
using Clock = std::chrono::steady_clock;
constexpr int block_width = LAB3_X;
constexpr int block_height = LAB3_Y;
constexpr int repeat_count = 10;
constexpr int warp_size = 32;
constexpr int warps_per_block = block_width * block_height / warp_size;
constexpr int row_tile_width = 4 * (warp_size - 2);
constexpr int row_tile_height = 2 * warps_per_block;
static_assert((block_width == 16 || block_width == 32) &&
              (block_height == 8 || block_height == 16));

struct Layout {
  int width;
  int height;
  int pitch;
  unsigned columns;
};

__device__ Byte Magnitude(int gx, int gy) {
  const int squared = gx * gx + gy * gy;
  return squared >= 255 * 255 ? 255 : static_cast<Byte>(sqrtf(squared) + 0.5f);
}

__device__ int2 Column(const Byte* row, int pitch) {
  const int top = row[-pitch];
  const int bottom = row[pitch];
  return make_int2(top + 2 * row[0] + bottom, bottom - top);
}

__device__ Byte SobelPixel(const Byte* p, int pitch) {
  const int2 left = Column(p - 1, pitch);
  const int2 center = Column(p, pitch);
  const int2 right = Column(p + 1, pitch);
  return Magnitude(right.x - left.x, left.y + 2 * center.y + right.y);
}

__device__ uchar4 SobelFour(const Byte* p, int pitch, int x, int width) {
  int2 left = Column(p - 1, pitch);
  int2 center = Column(p, pitch);
  Byte values[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int2 right = Column(p + i + 1, pitch);
    values[i] =
        x + i > 0 && x + i < width - 1
            ? Magnitude(right.x - left.x, left.y + 2 * center.y + right.y)
            : 0;
    left = center;
    center = right;
  }
  return make_uchar4(values[0], values[1], values[2], values[3]);
}

__global__ void GlobalSobel(const Byte* input, Byte* output, Layout image) {
  const int x = (blockIdx.x % image.columns) * block_width + threadIdx.x;
  const int y = (blockIdx.x / image.columns) * block_height + threadIdx.y;
  if (x < image.width && y < image.height) {
    const std::size_t i = static_cast<std::size_t>(y) * image.pitch + x;
    output[i] = x > 0 && x < image.width - 1 && y > 0 && y < image.height - 1
                    ? SobelPixel(input + i, image.pitch)
                    : 0;
  }
}

__global__ void ScalarTile(const Byte* input, Byte* output, Layout image) {
  __shared__ Byte tile[(block_height + 2) * (block_width + 2)];
  const int first_x = (blockIdx.x % image.columns) * block_width;
  const int first_y = (blockIdx.x / image.columns) * block_height;
  const int lane = threadIdx.y * block_width + threadIdx.x;
  for (int i = lane; i < (block_width + 2) * (block_height + 2);
       i += block_width * block_height) {
    const int row = i / (block_width + 2);
    const int col = i % (block_width + 2);
    const int x = first_x + col - 1;
    const int y = first_y + row - 1;
    tile[i] = x >= 0 && x < image.width && y >= 0 && y < image.height
                  ? input[static_cast<std::size_t>(y) * image.pitch + x]
                  : 0;
  }
  __syncthreads();
  const int x = first_x + threadIdx.x;
  const int y = first_y + threadIdx.y;
  if (x < image.width && y < image.height) {
    output[static_cast<std::size_t>(y) * image.pitch + x] =
        x > 0 && x < image.width - 1 && y > 0 && y < image.height - 1
            ? SobelPixel(tile + (threadIdx.y + 1) * (block_width + 2) +
                             threadIdx.x + 1,
                         block_width + 2)
            : 0;
  }
}

__global__ void VectorTile(const Byte* input, Byte* output, Layout image) {
  __shared__ uchar4 tile[block_height + 2][block_width + 2];
  const int first_x = (blockIdx.x % image.columns) * block_width * 4;
  const int first_y = (blockIdx.x / image.columns) * block_height;
  const int lane = threadIdx.y * block_width + threadIdx.x;
  // A full aligned word on each side supplies the horizontal halo.
  for (int i = lane; i < (block_width + 2) * (block_height + 2);
       i += block_width * block_height) {
    const int row = i / (block_width + 2);
    const int col = i % (block_width + 2);
    const int x = first_x + 4 * (col - 1);
    const int y = first_y + row - 1;
    tile[row][col] =
        x >= 0 && x < image.pitch && y >= 0 && y < image.height
            ? *reinterpret_cast<const uchar4*>(
                  input + static_cast<std::size_t>(y) * image.pitch + x)
            : make_uchar4(0, 0, 0, 0);
  }
  __syncthreads();
  const int x = first_x + 4 * threadIdx.x;
  const int y = first_y + threadIdx.y;
  if (x < image.width && y < image.height) {
    const auto* p =
        reinterpret_cast<const Byte*>(&tile) +
        4 * ((threadIdx.y + 1) * (block_width + 2) + threadIdx.x + 1);
    *reinterpret_cast<uchar4*>(output +
                               static_cast<std::size_t>(y) * image.pitch + x) =
        y > 0 && y < image.height - 1
            ? SobelFour(p, 4 * (block_width + 2), x, image.width)
            : make_uchar4(0, 0, 0, 0);
  }
}

__device__ void LoadRow(const Byte* row, int x, int width, Byte* window) {
  const auto v = *reinterpret_cast<const uchar4*>(row + x);
  window[0] = x > 0 ? row[x - 1] : 0;
  window[1] = v.x;
  window[2] = v.y;
  window[3] = v.z;
  window[4] = v.w;
  window[5] = x + 4 < width ? row[x + 4] : 0;
}

__global__ void RowTile(const Byte* input, Byte* output, Layout image) {
  __shared__ uchar4 tile[row_tile_height + 2][warp_size];
  const int tid = threadIdx.y * block_width + threadIdx.x;
  const int lane = tid % warp_size;
  const int warp = tid / warp_size;
  const int first_x = (blockIdx.x % image.columns) * row_tile_width;
  const int first_y = (blockIdx.x / image.columns) * row_tile_height;
  const int x = first_x + 4 * (lane - 1);

  // Весь варп читает одну строку. Крайние слова дают левый и правый halo.
  for (int r = warp; r < row_tile_height + 2; r += warps_per_block) {
    const int y = first_y + r - 1;
    tile[r][lane] =
        x >= 0 && x < image.width && y >= 0 && y < image.height
            ? *reinterpret_cast<const uchar4*>(
                  input + static_cast<std::size_t>(y) * image.pitch + x)
            : make_uchar4(0, 0, 0, 0);
  }
  __syncthreads();

  // Для двух соседних строк результата хватает одного окна 6 на 4.
  const int y = first_y + 2 * warp;
  if (lane > 0 && lane < warp_size - 1 && x < image.width && y < image.height) {
    Byte window[24];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const auto* row = reinterpret_cast<const Byte*>(&tile[2 * warp + r]);
      LoadRow(row, 4 * lane, 4 * warp_size, window + 6 * r);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      if (y + i < image.height) {
        const auto offset = static_cast<std::size_t>(y + i) * image.pitch + x;
        *reinterpret_cast<uchar4*>(output + offset) =
            y + i > 0 && y + i < image.height - 1
                ? SobelFour(window + 7 + 6 * i, 6, x, image.width)
                : make_uchar4(0, 0, 0, 0);
      }
    }
  }
}

__global__ void WindowSobel(const Byte* input, Byte* output, Layout image) {
  const int x = 4 * ((blockIdx.x % image.columns) * block_width + threadIdx.x);
  const int y = (blockIdx.x / image.columns) * block_height + threadIdx.y;
  if (x >= image.width || y >= image.height) {
    return;
  }
  const std::size_t offset = static_cast<std::size_t>(y) * image.pitch;
  uchar4 result = make_uchar4(0, 0, 0, 0);
  if (y > 0 && y < image.height - 1) {
    Byte window[18];
    LoadRow(input + offset - image.pitch, x, image.width, window);
    LoadRow(input + offset, x, image.width, window + 6);
    LoadRow(input + offset + image.pitch, x, image.width, window + 12);
    result = SobelFour(window + 7, 6, x, image.width);
  }
  *reinterpret_cast<uchar4*>(output + offset + x) = result;
}

void Check(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
}

void Launch(const Byte* input, Byte* output, Layout image, Mode mode) {
  int tile_width = block_width;
  int tile_height = block_height;
  if (mode == Mode::kShared && !LAB3_BASE) {
    tile_width = row_tile_width;
    tile_height = row_tile_height;
  } else if (mode == Mode::kWindow || mode == Mode::kLinear) {
    tile_width = block_width * 4;
  }
  image.columns = (image.width - 1) / tile_width + 1;
  const std::size_t blocks = static_cast<std::size_t>(image.columns) *
                             ((image.height - 1) / tile_height + 1);
  if (blocks > std::numeric_limits<int>::max()) {
    throw std::runtime_error("Image needs too many blocks");
  }
  const dim3 threads(block_width, block_height);
  if (mode == Mode::kGlobal) {
    GlobalSobel<<<blocks, threads>>>(input, output, image);
  } else if (mode == Mode::kWindow) {
    WindowSobel<<<blocks, threads>>>(input, output, image);
  } else if (mode == Mode::kLinear) {
    VectorTile<<<blocks, threads>>>(input, output, image);
  } else if (LAB3_BASE) {
    ScalarTile<<<blocks, threads>>>(input, output, image);
  } else {
    RowTile<<<blocks, threads>>>(input, output, image);
  }
  Check(cudaGetLastError());
}

auto MakeEvent() {
  cudaEvent_t event = nullptr;
  Check(cudaEventCreate(&event));
  return std::unique_ptr<std::remove_pointer_t<cudaEvent_t>,
                         decltype(&cudaEventDestroy)>(event, cudaEventDestroy);
}

double Milliseconds(Clock::duration duration) {
  return std::chrono::duration<double, std::milli>(duration).count();
}

std::array<double, 4> MeasurePass(const Image& input, Image& output,
                                  Layout image, Mode mode, Byte* buffer,
                                  cudaEvent_t begin, cudaEvent_t end) {
  Byte* edges = buffer + static_cast<std::size_t>(image.pitch) * image.height;
  const auto start = Clock::now();
  Check(cudaMemcpy2D(buffer, image.pitch, input.pixels.data(), image.width,
                     image.width, image.height, cudaMemcpyHostToDevice));
  Check(cudaStreamSynchronize(nullptr));
  const auto uploaded = Clock::now();
  Check(cudaEventRecord(begin));
  Launch(buffer, edges, image, mode);
  Check(cudaEventRecord(end));
  Check(cudaEventSynchronize(end));
  const auto finished = Clock::now();
  Check(cudaMemcpy2D(output.pixels.data(), image.width, edges, image.pitch,
                     image.width, image.height, cudaMemcpyDeviceToHost));
  const auto copied = Clock::now();
  float filter_ms = 0;
  Check(cudaEventElapsedTime(&filter_ms, begin, end));
  return {Milliseconds(uploaded - start), filter_ms,
          Milliseconds(copied - finished), Milliseconds(copied - start)};
}

}  // namespace

Image RunSobel(const Image& input, Mode mode) {
  const Layout image{input.width, input.height, (input.width + 3) / 4 * 4, 0};
  const std::size_t bytes =
      static_cast<std::size_t>(image.pitch) * image.height;
  Byte* pointer = nullptr;
  Check(cudaMalloc(&pointer, 2 * bytes));
  const std::unique_ptr<Byte, decltype(&cudaFree)> buffer(pointer, cudaFree);
  const auto begin = MakeEvent();
  const auto end = MakeEvent();
  Image output{image.width, image.height,
               std::vector<Byte>(input.pixels.size())};
  std::array<std::array<double, repeat_count>, 4> timings;
  Check(cudaMemset(pointer, 0, bytes));
  Check(cudaStreamSynchronize(nullptr));
  MeasurePass(input, output, image, mode, pointer, begin.get(), end.get());
  for (int repeat = 0; repeat < repeat_count; ++repeat) {
    const auto pass = MeasurePass(input, output, image, mode, pointer,
                                  begin.get(), end.get());
    for (std::size_t stage = 0; stage < pass.size(); ++stage) {
      timings[stage][repeat] = pass[stage];
    }
  }
  for (auto& values : timings) {
    std::sort(values.begin(), values.end());
  }
  const auto median = [&](int i) {
    return (timings[i][4] + timings[i][5]) / 2;
  };
  std::cout << "h2d_ms=" << median(0) << " filter_ms=" << median(1)
            << " d2h_ms=" << median(2) << " total_ms=" << median(3) << '\n';
  return output;
}
