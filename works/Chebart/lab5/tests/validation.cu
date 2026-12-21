#include <cuda_runtime.h>
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/sequence.h>

#include <cstddef>
#include <exception>
#include <fstream>
#include <ios>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "batch.h"
#include "kernels.h"
#include "model.h"
#include "scan.h"
#include "utils.h"

namespace {

struct IsError {
  __host__ __device__ bool operator()(int value) const { return value != 0; }
};

void CheckScan(const std::vector<int>& h_mask, int offset = 0) {
  const int count = h_mask.size() - offset;
  thrust::device_vector<int> d_mask(h_mask);
  thrust::device_vector<int> d_indices(count);
  thrust::device_vector<int> d_expected(count);
  thrust::sequence(d_indices.begin(), d_indices.end());
  const auto end =
      thrust::copy_if(d_indices.begin(), d_indices.end(),
                      d_mask.begin() + offset, d_expected.begin(), IsError{});
  std::vector<int> h_expected(end - d_expected.begin());
  thrust::copy(d_expected.begin(), end, h_expected.begin());

  const Compaction result = CompactErrors(d_mask.data().get() + offset, count);
  if (result.h_indices != h_expected) {
    throw std::runtime_error("Compaction differs from thrust::copy_if");
  }
  std::cout << "scan n=" << count << " errors=" << h_expected.size()
            << " gpu_ms=" << result.gpu_ms << '\n';
}

void CheckScanCases() {
  CheckScan({});
  CheckScan({1});
  std::mt19937 random(42);
  // Границы блоков при обработке одного, двух и четырёх элементов на поток.
  // При 1024 элементах в блоке последняя маска требует трёх уровней Scan.
  const int sizes[]{255,  256,  257,  511,   512,   513,
                    1023, 1024, 1025, 10000, 70019, 1024 * 1024 + 1};
  for (int n : sizes) {
    CheckScan(std::vector<int>(n, 0));
    CheckScan(std::vector<int>(n, 1));
    std::vector<int> h_mask(n);
    for (int& value : h_mask) {
      value = random() % 3 == 0;
    }
    CheckScan(h_mask);
  }

  // Хвосты из двух и трёх элементов после полной четвёрки.
  CheckScan({1, 0, 1, 1, 0, 1});
  CheckScan({1, 0, 1, 1, 0, 1, 1});

  // Начало среза смещено на один int. Индексы считаем от начала среза.
  CheckScan({1, 0, 1, 0, 1}, 1);
  CheckScan({1, 0, 1, 0, 1, 0, 1, 1}, 1);
}

void WriteTensor(std::ofstream& output, const float* d_values,
                 std::size_t count) {
  std::vector<float> h_values(count);
  CheckCuda(cudaMemcpy(h_values.data(), d_values, count * sizeof(float),
                       cudaMemcpyDeviceToHost),
            "download validation tensor");
  output.write(reinterpret_cast<const char*>(h_values.data()),
               count * sizeof(float));
}

void DumpPreprocessing(std::ofstream& output) {
  constexpr int WINDOWS = 2 * CROP_PADDING + 1;
  constexpr int BATCH = WINDOWS * WINDOWS * 2;
  Dataset data;
  data.h_pixels.resize(BATCH * IMAGE_PIXELS);
  data.h_labels.resize(BATCH);
  std::mt19937 random(42);
  for (auto& pixel : data.h_pixels) {
    pixel = random() % 256;
  }

  int h_order[BATCH];
  Augmentation h_crops[BATCH];
  for (int idx = 0; idx < BATCH; ++idx) {
    h_order[idx] = BATCH - 1 - idx;
    h_crops[idx] = {idx / (2 * WINDOWS), idx / 2 % WINDOWS, idx % 2 == 1};
  }

  output.write(reinterpret_cast<const char*>(data.h_pixels.data()),
               data.h_pixels.size());

  Batch cpu;
  Batch gpu;
  PrepareBatch(cpu, BATCH, true);
  PrepareBatch(gpu, BATCH, false);

  for (Batch* batch : {&cpu, &gpu}) {
    StageBatch(*batch, data, h_order, 0, BATCH, h_crops);
    UploadBatch(*batch, BATCH, DEFAULT_BLOCK_SIZE, nullptr);
    WriteTensor(output, batch->d_inputs, data.h_pixels.size());

    StageBatch(*batch, data, nullptr, 0, BATCH);
    UploadBatch(*batch, BATCH, DEFAULT_BLOCK_SIZE, nullptr);
    WriteTensor(output, batch->d_inputs, data.h_pixels.size());
  }

  ReleaseBatch(cpu);
  ReleaseBatch(gpu);
}

void DumpModel(std::ofstream& output) {
  constexpr int BATCH = 3;
  Cnn model = MakeModel();
  PrepareModel(model, InitializeParameters(model, DEFAULT_SEED), BATCH + 1,
               true);

  std::vector<float> h_inputs(BATCH * IMAGE_PIXELS);
  std::mt19937 random(45);
  std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
  for (float& input : h_inputs) {
    input = uniform(random);
  }
  const int h_labels[BATCH]{2, 70, 99};

  thrust::device_vector<float> d_inputs(h_inputs);
  thrust::device_vector<int> d_labels(h_labels, h_labels + BATCH);
  thrust::device_vector<float> d_probabilities(BATCH * CLASS_COUNT);
  thrust::device_vector<int> d_predictions(BATCH);
  thrust::device_vector<BatchMetrics> d_metrics(1);

  const float* d_logits =
      model.Forward(d_inputs.data().get(), BATCH, DEFAULT_BLOCK_SIZE);
  SoftmaxCrossEntropy<<<BATCH, ROW_BLOCK_SIZE, 0, model.stream>>>(
      d_logits, d_labels.data().get(), d_probabilities.data().get(),
      model.classifier_output.d_output_gradient, d_predictions.data().get(),
      nullptr, d_metrics.data().get(), BATCH);
  model.Backward(d_inputs.data().get(), BATCH, DEFAULT_BLOCK_SIZE);
  CheckCuda(cudaStreamSynchronize(model.stream), "complete model validation");

  // Порядок тензоров совпадает с чтением в check_model из tests/reference.py.
  WriteTensor(output, d_inputs.data().get(), h_inputs.size());
  WriteTensor(output, model.d_parameters, model.parameter_count);
  for (const ConvLayer& layer : model.convolutions) {
    const int spatial = ConvOutputSpatial(layer);
    WriteTensor(output, layer.d_output,
                BATCH * layer.output_channels * spatial * spatial);
  }
  WriteTensor(output, model.hidden.d_output, BATCH * NORM_FEATURES);
  WriteTensor(output, model.d_norm_output, BATCH * NORM_FEATURES);
  WriteTensor(output, model.classifier_hidden.d_output,
              BATCH * model.classifier_hidden.output_size);
  WriteTensor(output, d_logits, BATCH * CLASS_COUNT);
  WriteTensor(output, d_probabilities.data().get(), BATCH * CLASS_COUNT);
  WriteTensor(output, model.classifier_output.d_output_gradient,
              BATCH * CLASS_COUNT);
  WriteTensor(output, model.d_gradients, model.parameter_count);
  const BatchMetrics metrics = d_metrics[0];
  const float loss = metrics.loss_sum / BATCH;
  output.write(reinterpret_cast<const char*>(&loss), sizeof(loss));

  SgdStep(model, DEFAULT_LEARNING_RATE, DEFAULT_BLOCK_SIZE);
  CheckCuda(cudaStreamSynchronize(model.stream), "complete SGD validation");
  WriteTensor(output, model.d_parameters, model.parameter_count);
  ReleaseModel(model);
}

void DumpLayerNorm(std::ofstream& output, int features, int offset) {
  constexpr int BATCH = 3;

  // Смещение на один float позволяет проверить невыровненный вход.
  std::vector<float> h_inputs(offset + BATCH * features);
  std::vector<float> h_gamma(features);
  std::vector<float> h_beta(features);
  for (int col = 0; col < features; ++col) {
    h_inputs[offset + col] = static_cast<float>(col % 13 - 6) / 4.0f;
    h_inputs[offset + features + col] =
        col % 2 == 0 ? 1.0f / 1024 : -1.0f / 1024;
    h_inputs[offset + 2 * features + col] = 2.0f;
    h_gamma[col] = static_cast<float>(col % 11 - 3) / 4.0f;
    h_beta[col] = static_cast<float>(col % 7 - 2) / 8.0f;
  }

  std::vector<float> h_upstream(BATCH * features);
  for (int idx = 0; idx < BATCH * features; ++idx) {
    h_upstream[idx] = static_cast<float>(idx % 9 - 4) / 8.0f;
  }

  thrust::device_vector<float> d_inputs(h_inputs);
  thrust::device_vector<float> d_gamma(h_gamma);
  thrust::device_vector<float> d_beta(h_beta);
  thrust::device_vector<float> d_upstream(h_upstream);
  thrust::device_vector<float> d_normalized(BATCH * features);
  thrust::device_vector<float> d_inverse_stddev(BATCH);
  thrust::device_vector<float> d_outputs(BATCH * features);
  thrust::device_vector<float> d_input_gradients(BATCH * features);
  thrust::device_vector<float> d_gamma_gradients(features);
  thrust::device_vector<float> d_beta_gradients(features);

  LayerNormForward<<<BATCH, ROW_BLOCK_SIZE>>>(
      d_inputs.data().get() + offset, d_gamma.data().get(), d_beta.data().get(),
      d_normalized.data().get(), d_inverse_stddev.data().get(),
      d_outputs.data().get(), features);
  LayerNormBackward<<<BATCH, ROW_BLOCK_SIZE>>>(
      d_upstream.data().get(), d_normalized.data().get(),
      d_inverse_stddev.data().get(), d_gamma.data().get(),
      d_input_gradients.data().get(), features);
  const int num_blocks = (features + ROW_BLOCK_SIZE - 1) / ROW_BLOCK_SIZE;
  LayerNormParameterGradients<<<num_blocks, ROW_BLOCK_SIZE>>>(
      d_upstream.data().get(), d_normalized.data().get(),
      d_gamma_gradients.data().get(), d_beta_gradients.data().get(), BATCH,
      features);
  CheckCuda(cudaDeviceSynchronize(), "complete LayerNorm validation");

  WriteTensor(output, d_inputs.data().get() + offset, BATCH * features);
  for (const auto* d_values :
       {&d_gamma, &d_beta, &d_upstream, &d_outputs, &d_input_gradients,
        &d_gamma_gradients, &d_beta_gradients, &d_normalized,
        &d_inverse_stddev}) {
    WriteTensor(output, d_values->data().get(), d_values->size());
  }
}

void DumpExtremeLoss(std::ofstream& output) {
  constexpr int BATCH = 4;
  std::vector<float> h_logits(BATCH * CLASS_COUNT, -1000.0f);
  h_logits[0] = 1000.0f;
  h_logits[2] = 999.0f;
  h_logits[CLASS_COUNT + 1] = -999.0f;
  // Третья строка постоянна, в четвёртой равны максимумы на краях.
  h_logits[3 * CLASS_COUNT] = 1000.0f;
  h_logits[4 * CLASS_COUNT - 1] = 1000.0f;
  const int h_labels[BATCH]{99, 1, 0, 99};
  const int h_expected[BATCH]{0, 1, 0, 0};
  thrust::device_vector<int> d_errors(BATCH);
  thrust::device_vector<float> d_logits(h_logits);
  thrust::device_vector<int> d_labels(h_labels, h_labels + BATCH);
  thrust::device_vector<float> d_probabilities(BATCH * CLASS_COUNT);
  thrust::device_vector<float> d_gradients(BATCH * CLASS_COUNT);
  thrust::device_vector<int> d_predictions(BATCH);
  thrust::device_vector<BatchMetrics> d_metrics(1);

  SoftmaxCrossEntropy<<<BATCH, ROW_BLOCK_SIZE>>>(
      d_logits.data().get(), d_labels.data().get(),
      d_probabilities.data().get(), d_gradients.data().get(),
      d_predictions.data().get(), d_errors.data().get(), d_metrics.data().get(),
      BATCH);
  CheckCuda(cudaDeviceSynchronize(), "complete extreme-logit validation");

  for (int item = 0; item < BATCH; ++item) {
    const int error = h_expected[item] != h_labels[item];
    if (d_predictions[item] != h_expected[item] || d_errors[item] != error) {
      throw std::runtime_error("Wrong argmax or error mask");
    }
  }

  WriteTensor(output, d_logits.data().get(), h_logits.size());
  WriteTensor(output, d_probabilities.data().get(), h_logits.size());
  WriteTensor(output, d_gradients.data().get(), h_logits.size());
  const BatchMetrics metrics = d_metrics[0];
  const float loss = metrics.loss_sum / BATCH;
  output.write(reinterpret_cast<const char*>(&loss), sizeof(loss));
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 3 && std::string_view(argv[1]) == "--initial") {
      const Cnn model = MakeModel();
      WriteCheckpoint(argv[2], InitializeParameters(model, DEFAULT_SEED));
      return 0;
    }
    if (argc != 2) {
      throw std::invalid_argument(
          "Usage: check_cnn --scan | --initial FILE | DUMP_FILE");
    }
    if (std::string_view(argv[1]) == "--scan") {
      CheckScanCases();
      return 0;
    }

    std::ofstream output(argv[1], std::ios::binary);
    DumpPreprocessing(output);
    DumpModel(output);
    DumpLayerNorm(output, 7, 1);
    DumpLayerNorm(output, NORM_FEATURES, 0);
    DumpExtremeLoss(output);
    output.close();
    if (!output) {
      throw std::runtime_error("Cannot write validation tensors");
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
