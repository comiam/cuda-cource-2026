#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "scan.h"
#include "utils.h"

namespace {

constexpr int SCAN_BLOCK_SIZE = 256;
constexpr int ITEMS_PER_THREAD = sizeof(int4) / sizeof(int);
constexpr int BANK_COUNT = 32;
constexpr int ITEMS_PER_BLOCK = SCAN_BLOCK_SIZE * ITEMS_PER_THREAD;

// first кратен четырём. Достаточно проверить выравнивание начала среза.
// Хвост и невыровненные срезы на внутренних уровнях читаем поэлементно.
__device__ int4 LoadGroup(const int* d_values, int first, int n) {
  if (n - first >= ITEMS_PER_THREAD &&
      reinterpret_cast<std::uintptr_t>(d_values) % alignof(int4) == 0) {
    return *reinterpret_cast<const int4*>(d_values + first);
  }

  return make_int4(first < n ? d_values[first] : 0,
                   first + 1 < n ? d_values[first + 1] : 0,
                   first + 2 < n ? d_values[first + 2] : 0,
                   first + 3 < n ? d_values[first + 3] : 0);
}

__device__ void StoreGroup(int* d_offsets, int first, int n, int4 prefix) {
  if (n - first >= ITEMS_PER_THREAD &&
      reinterpret_cast<std::uintptr_t>(d_offsets) % alignof(int4) == 0) {
    *reinterpret_cast<int4*>(d_offsets + first) = prefix;
    return;
  }

  if (first < n) {
    d_offsets[first] = prefix.x;
  }
  if (first + 1 < n) {
    d_offsets[first + 1] = prefix.y;
  }
  if (first + 2 < n) {
    d_offsets[first + 2] = prefix.z;
  }
  if (first + 3 < n) {
    d_offsets[first + 3] = prefix.w;
  }
}

// После каждых 32 слов пропускаем одно. На следующем уровне дерева
// индексы с шагом в 32 слова попадают в разные банки.
__device__ int SharedIndex(int idx) { return idx + idx / BANK_COUNT; }

__global__ void ScanBlocks(const int* d_values, int* d_offsets, int* d_sums,
                           int n) {
  __shared__ int values[SCAN_BLOCK_SIZE + SCAN_BLOCK_SIZE / BANK_COUNT];
  const int lane = threadIdx.x;

  // Поток считает префиксы своей четвёрки в регистрах. В дереве блока
  // участвует только её сумма, хвост дополняем нулями до барьеров.
  const int first = blockIdx.x * ITEMS_PER_BLOCK + lane * ITEMS_PER_THREAD;
  const int4 group = LoadGroup(d_values, first, n);
  const int first_two = group.x + group.y;
  const int first_three = first_two + group.z;
  values[SharedIndex(lane)] = first_three + group.w;

  // На подъёме собираем суммы поддеревьев.
  for (int stride = 1; stride < SCAN_BLOCK_SIZE; stride *= 2) {
    __syncthreads();
    const int end = (lane + 1) * 2 * stride - 1;
    if (end < SCAN_BLOCK_SIZE) {
      values[SharedIndex(end)] += values[SharedIndex(end - stride)];
    }
  }

  __syncthreads();
  if (lane == 0) {
    const int root = SharedIndex(SCAN_BLOCK_SIZE - 1);
    d_sums[blockIdx.x] = values[root];
    values[root] = 0;
  }

  // На спуске передаём левому потомку префикс родителя, правому прибавляем
  // левую сумму.
  for (int stride = SCAN_BLOCK_SIZE / 2; stride > 0; stride /= 2) {
    __syncthreads();
    const int end = (lane + 1) * 2 * stride - 1;
    if (end < SCAN_BLOCK_SIZE) {
      const int left = SharedIndex(end - stride);
      const int right = SharedIndex(end);
      const int left_sum = values[left];
      values[left] = values[right];
      values[right] += left_sum;
    }
  }

  __syncthreads();

  // Прибавляем сумму предшествующих четвёрок к локальным префиксам.
  const int offset = values[SharedIndex(lane)];
  StoreGroup(d_offsets, first, n,
             make_int4(offset, offset + group.x, offset + first_two,
                       offset + first_three));
}

__global__ void AddBlockOffsets(int* d_offsets, const int* d_block_offsets,
                                int n) {
  const int idx = blockIdx.x * SCAN_BLOCK_SIZE + threadIdx.x;
  if (idx < n) {
    // Здесь у потока один индекс, поэтому номер блока Scan вычисляем по idx.
    d_offsets[idx] += d_block_offsets[idx / ITEMS_PER_BLOCK];
  }
}

__global__ void ScatterErrors(const int* d_mask, const int* d_offsets,
                              int* d_indices, int* d_count, int n) {
  const int idx = blockIdx.x * SCAN_BLOCK_SIZE + threadIdx.x;
  if (idx < n && d_mask[idx] != 0) {
    // Смещение равно числу ошибок строго до idx. Каждой единице маски
    // соответствует своя позиция, поэтому порядок сохраняется без атомиков.
    d_indices[d_offsets[idx]] = idx;
  }
  if (idx == n - 1) {
    *d_count = d_offsets[idx] + d_mask[idx];
  }
}

int ScanBlocksCount(int n) { return 1 + (n - 1) / ITEMS_PER_BLOCK; }

int ElementBlocksCount(int n) { return 1 + (n - 1) / SCAN_BLOCK_SIZE; }

int ScratchSize(int n) {
  const int num_blocks = ScanBlocksCount(n);
  if (num_blocks == 1) {
    return 1;
  }
  return 2 * num_blocks + ScratchSize(num_blocks);
}

void ScanLevel(const int* d_values, int* d_offsets, int* d_scratch, int n) {
  const int num_blocks = ScanBlocksCount(n);
  ScanBlocks<<<num_blocks, SCAN_BLOCK_SIZE>>>(d_values, d_offsets, d_scratch,
                                              n);
  CheckCuda(cudaGetLastError(), "scan blocks");
  if (num_blocks > 1) {
    // В начале d_scratch лежат суммы блоков, за ними их смещения.
    // Остаток буфера передаём следующему уровню рекурсии.
    int* d_block_offsets = d_scratch + num_blocks;
    ScanLevel(d_scratch, d_block_offsets, d_block_offsets + num_blocks,
              num_blocks);
    AddBlockOffsets<<<ElementBlocksCount(n), SCAN_BLOCK_SIZE>>>(
        d_offsets, d_block_offsets, n);
    CheckCuda(cudaGetLastError(), "add block offsets");
  }
}

}  // namespace

Compaction CompactErrors(const int* d_mask, int n) {
  Compaction result;
  if (n == 0) {
    return result;
  }

  int* d_scratch = nullptr;
  const std::size_t size = n;

  // Выравниваем начало d_offsets на 16 байт для векторной записи.
  const int groups = (ScratchSize(n) + ITEMS_PER_THREAD - 1) / ITEMS_PER_THREAD;
  const int scratch_count = groups * ITEMS_PER_THREAD;
  CheckCuda(
      cudaMalloc(&d_scratch, (2 * size + 1 + scratch_count) * sizeof(int)),
      "allocate scan buffers");
  int* d_offsets = d_scratch + scratch_count;
  int* d_indices = d_offsets + size;
  int* d_count = d_indices + size;

  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  CheckCuda(cudaEventCreate(&start), "create scan start event");
  CheckCuda(cudaEventCreate(&stop), "create scan stop event");
  CheckCuda(cudaEventRecord(start), "start scan");
  ScanLevel(d_mask, d_offsets, d_scratch, n);
  ScatterErrors<<<ElementBlocksCount(n), SCAN_BLOCK_SIZE>>>(
      d_mask, d_offsets, d_indices, d_count, n);
  CheckCuda(cudaGetLastError(), "scatter errors");
  CheckCuda(cudaEventRecord(stop), "stop scan");
  CheckCuda(cudaEventSynchronize(stop), "wait for scan");
  CheckCuda(cudaEventElapsedTime(&result.gpu_ms, start, stop), "measure scan");

  int count = 0;
  CheckCuda(cudaMemcpy(&count, d_count, sizeof(int), cudaMemcpyDeviceToHost),
            "read error count");
  result.h_indices.resize(count);
  if (count > 0) {
    CheckCuda(cudaMemcpy(result.h_indices.data(), d_indices,
                         count * sizeof(int), cudaMemcpyDeviceToHost),
              "read error indices");
  }

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaFree(d_scratch);
  return result;
}
