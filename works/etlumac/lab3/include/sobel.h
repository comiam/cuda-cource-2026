#ifndef LAB3_INCLUDE_SOBEL_H_
#define LAB3_INCLUDE_SOBEL_H_

#include <vector>

// Варианты ядра:
//   kGlobal  - один поток считает один пиксель, все пиксели окрестности
//              читаются из глобальной памяти;
//   kShared    - блок сначала грузит тайл с рамкой в shared memory (цикл по
//                линейному индексу клетки);
//   kSharedOpt - оптимизация shared: тайл грузится без цикла, деления и
//                остатка, каждый поток грузит свой пиксель, а потоки на краю
//                блока ещё и рамку.
enum class SobelVariant { kGlobal, kShared, kSharedOpt };

// Применяет оператор Собеля к серой картинке на GPU выбранным вариантом ядра.
// input - серая картинка width x height, пиксели лежат по строкам: пиксель
// (x, y) находится под номером y * width + x.
// Результат записывается в *output (функция сама задаёт ему нужную длину).
// На внешней рамке результат равен нулю.
void SobelOnGpu(const std::vector<unsigned char>& input, int width, int height,
                SobelVariant variant, std::vector<unsigned char>* output);

// Время одного запуска ядра в миллисекундах (только ядро, без копирований).
// d_input и d_output - уже лежащие на GPU картинка и результат (width * height
// байт). Блок потоков block_x x block_y; для shared поддерживаются блоки
// 8x8, 16x16, 32x8 и 32x32 (оба варианта), для global - любые.
float TimeSobelKernel(const unsigned char* d_input, unsigned char* d_output,
                      int width, int height, SobelVariant variant, int block_x,
                      int block_y);

#endif  // LAB3_INCLUDE_SOBEL_H_