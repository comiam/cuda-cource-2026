#ifndef LAB3_SOBEL_H_
#define LAB3_SOBEL_H_

#include <cuda_runtime.h>

#include <cstddef>

enum class Filter { kGlobal, kSharedLinear, kSharedRows, kGlobalSliding };

void CheckCuda(cudaError_t status, const char* operation);

class DeviceImage {
 public:
  explicit DeviceImage(std::size_t bytes);
  ~DeviceImage();
  DeviceImage(const DeviceImage&) = delete;
  DeviceImage& operator=(const DeviceImage&) = delete;

  unsigned char* Data() const { return data_; }
  void Upload(const unsigned char* input) const;
  void Download(unsigned char* output) const;

 private:
  std::size_t bytes_;
  unsigned char* data_{};
};

void LaunchSobel(const DeviceImage& input, const DeviceImage& output, int width,
                 int height, Filter filter, dim3 block);

#endif  // LAB3_SOBEL_H_
