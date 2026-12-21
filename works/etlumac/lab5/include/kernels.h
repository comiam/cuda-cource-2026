// Свои CUDA-ядра, не связанные с конкретным слоем сети: ReLU, сумма по
// столбцам (переиспользуется для bias-градиентов), LayerNorm, softmax +
// cross-entropy, шаг SGD и Scan для списка ошибок.
//
// Свёрточные и pooling-слои (cuDNN) — отдельно, в conv_block.h/.cu, так как
// это не свои ядра, а обёртка над готовыми cuDNN-вызовами. Линейные слои на
// cuBLAS вызываются прямо из model.cu (там же, где собраны их веса) —
// отдельного заголовка для них не заводим, как и в Lab 4 для Linear1/2.
#ifndef LAB5_KERNELS_H_
#define LAB5_KERNELS_H_

#include "common.h"

// ---------------------------------------------------------------------
// ReLU и bias — простые Map-ядра, общие для всех полносвязных слоёв
// ---------------------------------------------------------------------

// y[i] = max(x[i], 0)   для i in [0, count)
void LaunchReluForward(const float* x, float* y, int count);

// dx[i] = (y[i] > 0) ? dy[i] : 0   -- знак y совпадает со знаком x, поэтому
// отдельно хранить x не нужно, достаточно выхода forward.
void LaunchReluBackward(const float* dy, const float* y, float* dx, int count);

// y[n, f] += bias[f]   для n in [0, n_rows), f in [0, n_cols)
void LaunchAddBias(float* y, const float* bias, int n_rows, int n_cols);

// out[col] = sum_n mat[n, col]   -- тот же общий Reduce по столбцам, что и
// LaunchColumnWeightedSum в Lab 4 (там же было для dW1/db1/dW2/db2), здесь
// используется только для bias-градиентов линейных слоёв (dW линейных слоёв
// считает cuBLAS, см. model.cu). Несколько блоков на столбец при
// необходимости, редукция в shared memory, объединение через atomicAdd —
// поэтому out обязан быть обнулён перед вызовом.
void LaunchColumnSum(const float* mat, int n_rows, int n_cols, float* out);

// ---------------------------------------------------------------------
// LayerNorm — своя реализация (см. lab5.md: написать самим)
// ---------------------------------------------------------------------

// Нормализует каждую строку x (n_rows, features) по оси признаков:
//   mean, var -- смещённая дисперсия (без поправки на несмещённость);
//   xhat = (x - mean) / sqrt(var + eps);
//   y = gamma * xhat + beta  (gamma/beta — по одному числу на признак,
//   общие для всех строк батча).
// mean_cache/rstd_cache (по одному числу на строку, размер n_rows) нужны
// backward-у, чтобы не пересчитывать mean/var заново.
void LaunchLayerNormForward(const float* x, const float* gamma,
                            const float* beta, float* y, float* mean_cache,
                            float* rstd_cache, int n_rows, int features,
                            float eps);

// Градиент по входу x. Вывод формулы — в комментарии рядом с ядром в
// kernels.cu. x — тот же указатель, что был в Forward.
void LaunchLayerNormBackwardInput(const float* dy, const float* x,
                                  const float* gamma, const float* mean_cache,
                                  const float* rstd_cache, float* dx,
                                  int n_rows, int features);

// Градиенты по gamma и beta — отдельное ядро с одним потоком на признак
// (а не на строку), потому что это сумма по батчу, а не по признакам.
void LaunchLayerNormBackwardParams(const float* dy, const float* x,
                                   const float* mean_cache,
                                   const float* rstd_cache, float* d_gamma,
                                   float* d_beta, int n_rows, int features);

// ---------------------------------------------------------------------
// Softmax + cross-entropy — своя реализация (см. lab5.md)
// ---------------------------------------------------------------------

// Устойчивый построчный softmax (вычитание максимума логита, log-sum-exp) и
// per-sample loss = -log(probs[label]), посчитанный из log-sum-exp и
// логита напрямую, а не из уже округлённой вероятности. probs нужны
// backward-у. per_sample_loss (n_rows чисел) усредняет вызывающий код на
// CPU одним cudaMemcpy — так же, как MSE в Lab 4.
void LaunchSoftmaxForward(const float* logits, const int* labels, float* probs,
                          float* per_sample_loss, int n_rows, int classes);

// dlogits = (probs - onehot(label)) / n_rows -- без материализации полного
// якобиана softmax, как и требует задание.
void LaunchSoftmaxCeBackward(const float* probs, const int* labels,
                             float* dlogits, int n_rows, int classes);

// predictions[n] = argmax_j logits[n, j]
void LaunchArgmax(const float* logits, int* predictions, int n_rows,
                  int classes);

// ---------------------------------------------------------------------
// SGD с моментом (как в Lab 4, но на весь плоский массив параметров сети)
// ---------------------------------------------------------------------

// velocity[i] = momentum * velocity[i] - lr * grad[i]; param[i] += velocity[i]
void LaunchSgdUpdate(float* params, const float* grads, float* velocity, int n,
                     float lr, float momentum);

// ---------------------------------------------------------------------
// Exclusive Scan + scatter для списка ошибочных предсказаний (lab5.md,
// раздел "Scan: соберите список ошибок модели"). Многоблочный
// "scan-then-fan" на Blelloch-scan, как в лекции 5: scan внутри блока (этим
// же ядром) -> scan сумм блоков (тем же ядром ещё раз, одним блоком) ->
// распространение смещений -> scatter. Без atomic-счётчика и без расчёта
// межблочных смещений на CPU.
// ---------------------------------------------------------------------

// mask[i] = (predictions[i] != labels[i]) ? 1 : 0
void LaunchBuildErrorMask(const int* predictions, const int* labels, int* mask,
                          int n);

// Exclusive scan массива in длины n одним уровнем блоков: каждый блок из
// threads потоков (степень двойки) скэнит свой кусок из threads элементов
// (хвост последнего блока, выходящий за n, считается нулями), пишет
// результат в out и сумму своего куска — в block_sums[blockIdx.x]. Грид —
// ceil(n / threads) блоков. Используется дважды: один раз с threads=256 для
// самого массива флагов ошибок, и ещё раз с одним блоком (grid=1,
// threads = ближайшая степень двойки, не меньшая числа блоков первого
// уровня) для scan массива block_sums — тогда out и block_sums второго
// уровня это и есть "scan сумм блоков".
void LaunchBlockScan(const int* in, int* out, int* block_sums, int n,
                     int blocks, int threads);

// out[i] += block_offsets[blockIdx(i)] -- распространяет на локальный scan
// уровня 0 межблочные смещения, полученные scan-ом уровня 1.
void LaunchAddBlockOffsets(int* out, const int* block_offsets, int n,
                           int threads);

// out_indices[scanned[i]] = original_indices[i]  для всех i с mask[i] == 1.
void LaunchScatterErrorIndices(const int* mask, const int* scanned,
                               const int* original_indices, int* out_indices,
                               int n, int threads);

// Оборачивает все шаги выше (BuildErrorMask, BlockScan уровня 0, BlockScan
// уровня 1 над суммами блоков, AddBlockOffsets, ScatterErrorIndices) в один
// вызов вместе со своими временными буферами (mask, scan, суммы блоков) —
// используется и в main.cu (eval), и в tests/test_scan.cu, чтобы не
// повторять одну и ту же оркестровку пяти ядер в двух местах. n <= 262144
// (не больше 1024 блоков по 256 потоков на уровне 0 — с запасом хватает на
// весь CIFAR-100 test, 10000 записей). out_indices должен вмещать n int.
// Возвращает точную длину результата.
int CollectErrorIndices(const int* predictions, const int* labels,
                        const int* original_indices, int n, int* out_indices);

#endif  // LAB5_KERNELS_H_