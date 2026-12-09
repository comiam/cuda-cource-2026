# Lab 1: smoke-тест CI

## Описание

Тестовая сдача для проверки автоматических запусков CI, не для слияния.
Одно CUDA-ядро вычисляет сумму, SAXPY и ReLU. В `coalesced` потоки читают
соседние пары, в `noncoalesced` — обходят плитку из 256 пар с перестановкой
индексов. Оба режима сохраняют исходный порядок результатов.

## Окружение

Целевое окружение: Linux, NVIDIA GPU, CUDA Toolkit, CMake 3.20 или новее.
Конкретные параметры хоста определяются окружением GPU CI.

## Компиляция

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target submission
```

## Запуск

```bash
./build/submission --help
./build/submission --input data/example.txt --output coalesced.txt
./build/submission --input data/example.txt --output strided.txt --mode noncoalesced
```

Программа читает `N alpha` и `N` пар `x y`. Пустой и некорректный вход
отклоняются с кодом `2`. Результат содержит по три числа на строку.

## Проверка корректности

Пример содержит отрицательные и положительные числа. В обоих режимах ожидается
одинаковый результат, приведённый в [эталоне](data/expected.txt). Отдельно CI
проверяет форматы и запуск на GPU.

## Результаты

Фактические результаты сборки и проверок публикуются в тестовом PR. Локальные
GPU-замеры в этот отчёт не включены.

## Выводы

Перестановка меняет соседство потоков при обращении к памяти, но не операции
и не место записи результата. Пустой вход не запускает ядро.

## Воспроизводимость

### Данные

Вход: [data/example.txt](data/example.txt). Эталон: [data/expected.txt](data/expected.txt).

### Полный запуск

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target submission
./build/submission --input data/example.txt --output coalesced.txt
./build/submission --input data/example.txt --output strided.txt --mode noncoalesced
diff -u data/expected.txt coalesced.txt
diff -u data/expected.txt strided.txt
```
