// Свои CUDA-ядра: Map-ядра для поэлементных операций и свой GPU Reduce.
//
// Ядра здесь работают только с "сырыми" указателями и размерами — без
// автоматического дифференцирования и без готовых слоёв. Каждая функция
// делает одну понятную вещь, как и в примерах с лекций (map/reduce).
#ifndef LAB4_KERNELS_H_
#define LAB4_KERNELS_H_

// ---------------------------------------------------------------------
// Forward (прямой проход)
// ---------------------------------------------------------------------

// Z1[n, h] = x[n] * W1[h] + b1[h]   для n in [0, n_rows), h in [0, hidden_dim)
// Вход один (input_dim == 1), поэтому "умножение на матрицу" здесь —
// это просто умножение скаляра x[n] на вектор весов W1. Это Map-ядро:
// каждый поток считает ровно один элемент Z1.
void LaunchLinear1Forward(const float* x, const float* w1, const float* b1,
                          int n_rows, float* z1);

// Y[n] = sum_h a1[n, h] * W2[h] + b2[0]   для n in [0, n_rows)
// Выход один, поэтому каждый поток суммирует свои 16 чисел сам, без
// отдельной shared-memory редукции — такой цикл из hidden_dim шагов дешёвый
// и простой для чтения.
void LaunchLinear2Forward(const float* a1, const float* w2, const float* b2,
                          int n_rows, float* y);

// ---------------------------------------------------------------------
// Backward (обратный проход)
// ---------------------------------------------------------------------

// dOut[n] = (2 / n_rows) * (y_hat[n] - y_true[n])
// Это производная MSE = (1/n_rows) * sum (y_hat - y_true)^2 по y_hat[n].
// Map-ядро: один поток — один элемент.
void LaunchOutputGrad(const float* y_hat, const float* y_true, int n_rows,
                      float* d_out);

// dA1[n, h] = dOut[n] * W2[h]
// Производная выхода второго слоя по входу a1 (до cuDNN-активации).
// Тоже Map-ядро: поток на каждый элемент dA1.
void LaunchHiddenGrad(const float* d_out, const float* w2, int n_rows,
                      float* d_a1);

// out[col] = sum_n mat[n, col] * (row_scale ? row_scale[n] : 1)
//
// Это и есть наш общий GPU Reduce (сумма с опциональным поэлементным
// умножением), применённый сразу к n_cols независимым столбцам матрицы
// n_rows x n_cols. При n_cols == 1 это ровно обычная редукция "список
// чисел -> одно число" (используется для db2 — тогда mat фактически
// одномерный массив из n_rows чисел, "столбец" один).
//
// На каждый столбец может уйти НЕСКОЛЬКО блоков (если n_rows велико) —
// каждый блок сводит свою часть строк в shared memory (как на слайдах про
// Reduce), а затем ровно один раз прибавляет свой итог в out[col] через
// atomicAdd. Так работает и при одном блоке на столбец, и при многих, и
// при "хвостовом" неполном блоке.
//
// ВАЖНО: вызывающий код обязан обнулить out[0 .. n_cols) перед вызовом
// (например, cudaMemset) — ядро прибавляет к тому, что там лежит, а не
// перезаписывает.
//
// Используется для:
//   dW1[h] = sum_n x[n]      * dZ1[n, h]   (mat = dZ1,  n_cols=16, row_scale=x)
//   db1[h] = sum_n dZ1[n, h]                (mat = dZ1,  n_cols=16,
//   row_scale=nullptr) dW2[h] = sum_n a1[n, h]  * dOut[n]      (mat = a1,
//   n_cols=16, row_scale=dOut) db2    = sum_n dOut[n]                  (mat =
//   dOut, n_cols=1,  row_scale=nullptr)
void LaunchColumnWeightedSum(const float* mat, int n_rows, int n_cols,
                             const float* row_scale, float* out);

// *result = sum_n (y_hat[n] - y_true[n])^2   (сумма квадратов ошибок,
// БЕЗ деления на n). Деление на n_rows (получение собственно MSE) делает
// вызывающий код на CPU после одного cudaMemcpy одного float — незачем
// гонять лишнее ядро ради одного деления.
//
// *result нужно обнулить перед вызовом (см. LaunchColumnWeightedSum выше)
// — тот же принцип: каждый блок сводит свою часть в shared memory и один
// раз прибавляет её через atomicAdd, поэтому корректно работает и для
// одного элемента, и для неполного последнего блока, и для многих блоков.
void LaunchSquaredErrorReduce(const float* y_hat, const float* y_true, int n,
                              float* result);

// ---------------------------------------------------------------------
// Обновление параметров (SGD)
// ---------------------------------------------------------------------

// param[i] -= lr * grad[i]   для i in [0, n)
// Одно и то же ядро обновляет все 49 параметров сети за один запуск,
// так как W1, b1, W2, b2 лежат подряд в одном массиве (см. common.h).
void LaunchSgdUpdate(float* param, const float* grad, int n, float lr);

#endif  // LAB4_KERNELS_H_
