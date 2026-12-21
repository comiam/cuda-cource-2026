// Чтение CIFAR-100 в "штатном бинарном формате без заголовка" (lab5.md):
// запись 3074 байта — coarse-метка (не используется), fine-метка, затем по
// 1024 байта каналов R, G, B (32x32, по строкам). Этот порядок каналов уже
// совпадает с NCHW, которого ждёт Model::Forward, поэтому конвертация —
// это просто uint8 -> float с нормализацией, без перестановки байт.
#ifndef LAB5_CIFAR100_DATA_H_
#define LAB5_CIFAR100_DATA_H_

#include <string>
#include <vector>

#include "common.h"

constexpr int cifar_pixels_per_channel = image_size * image_size;  // 1024
constexpr int cifar_pixel_bytes =
    image_channels * cifar_pixels_per_channel;             // 3072
constexpr int cifar_record_bytes = 2 + cifar_pixel_bytes;  // 3074

// Фиксированные по-канальные среднее/std (R, G, B), посчитанные заранее по
// официальной обучающей части CIFAR-100 (см. README, "Данные") — общие для
// train и eval, без пересчёта на лету. Это host-copy для README/документации
// и для кода на CPU; у ядра ConvertAndNormalizeKernel (cifar100_data.cu)
// своя __constant__-копия тех же чисел — обычный constexpr-массив не имеет
// адреса на устройстве, так что ядру видна не эта переменная, а та.
constexpr float cifar_channel_mean[image_channels] = {0.5071f, 0.4865f,
                                                      0.4409f};
constexpr float cifar_channel_std[image_channels] = {0.2673f, 0.2564f, 0.2762f};

struct Cifar100Data {
  std::vector<unsigned char> raw;  // весь файл, record_bytes на запись
  int num_records = 0;
  std::vector<int> order;  // order[i] — исходный индекс записи для позиции i
};

// Читает весь файл в память и проверяет его: непустой, длина кратна
// cifar_record_bytes, все fine-метки в [0, num_classes). false — любое из
// этого нарушено (по контракту это код возврата 2). Порядок обхода после
// загрузки — identity (см. UseIdentityOrder).
bool LoadCifar100(const std::string& path, Cifar100Data* data);

void UseIdentityOrder(Cifar100Data* data);

// Перемешивает порядок обхода для одной эпохи обучения (воспроизводимо
// благодаря seed).
void ShuffleEpoch(Cifar100Data* data, unsigned seed);

// Копирует на GPU батч [begin, begin+count) позиций текущего порядка обхода:
// d_images — не меньше count*3*32*32 float (нормализовано, NCHW);
// d_labels — не меньше count int (fine-метки);
// d_original_indices (может быть nullptr) — не меньше count int, исходные
// индексы записей в файле — нужны, если порядок обхода был перемешан и
// позже требуется сопоставить ошибки с исходным датасетом (Scan);
// d_scratch_pixels — буфер под сырые байты пикселей на GPU, не меньше
// count*3*32*32 байт, выделенный вызывающим кодом один раз на весь цикл
// обучения/оценки (не на каждый батч) — тот же принцип, что и с workspace
// cuDNN в ConvBlock, см. README.
void CopyBatchToDevice(const Cifar100Data& data, int begin, int count,
                       float* d_images, int* d_labels, int* d_original_indices,
                       unsigned char* d_scratch_pixels);

#endif  // LAB5_CIFAR100_DATA_H_