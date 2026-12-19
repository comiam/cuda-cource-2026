# Lab 3 — Оператор Собеля

## Описание

PNG декодируется в RGB или grayscale. Для RGB яркость считается целочисленно по формуле задания. CUDA-ядра вычисляют `sqrt(Gx² + Gy²)`, округляют до ближайшего целого и насыщают до 255. Внешняя рамка нулевая. При ширине или высоте меньше трёх всё изображение нулевое.

## Окружение

Проверки и замеры выполнены 13 декабря 2026 года на NVIDIA GeForce RTX 4060 Ti (16 ГиБ) в Linux x86_64 под WSL2. Драйвер Windows 610.88, CUDA Toolkit 12.8 (`nvcc` 12.8.93), GCC 13.3.0, CMake 3.28.3. Сборка Release для `sm_89` (`-DCMAKE_CUDA_ARCHITECTURES=89`). Для проверки использовались NumPy 2.5.5, Pillow и SciPy 1.18.1. PNG читает и записывает вложенная LodePNG.

## Компиляция

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target submission
```

## Запуск

```bash
./build/submission --help
./build/submission --input data/astronaut.png --output build/global.png
./build/submission --input data/astronaut.png --output build/shared.png --mode shared
./build/submission --input data/astronaut.png --output build/window.png --mode window
```

`global` — режим по умолчанию. Все режимы записывают 8-битный одноканальный PNG исходного размера. Вход — 8-битный PNG RGB или grayscale без прозрачности.

## Проверка корректности

Эталон состоит из двух корреляций SciPy с масками задания. Тест сравнивает яркость пикселей, печатает максимальную ошибку и число несовпадений, проверяет точный ноль на рамке. Допуск внутри изображения — 5 уровней. [Скрипт проверки](tests/check.py)

| Вход | Режимы | Ожидалось | Результат на GPU |
| --- | --- | --- | --- |
| Постоянное изображение | `global`, `shared`, `window` | Все пиксели нулевые | Совпало |
| Градиент `3×3` | `global`, `shared`, `window` | Центр 40, рамка 0 | Совпало |
| Изображения шириной 2 или высотой 1 | `global`, `shared`, `window` | Все пиксели нулевые | Совпало |
| Случайный RGB `131×19` | `global`, `shared`, `window` | В пределах допуска SciPy | Максимальная ошибка 0 |
| Фото NASA `512×512` | Все четыре ядра | В пределах допуска SciPy | Максимальная ошибка 0 |
| Три масштабированных фото | Все четыре ядра, блоки `16×8` и `32×8` | В пределах допуска SciPy | Максимальная ошибка 0 |
| PNG с прозрачностью | По умолчанию | Код 2 | Код 2 |

Все четыре GPU-версии записали один и тот же PNG для фото NASA. В отчёте приведён вывод `WindowSobel`. Яркость всех пикселей совпала с эталоном. [Вход PNG](data/astronaut.png) · [Результат GPU](data/gpu-edges.png) · [Эталон SciPy](data/reference-edges.png)

## Результаты

Время фильтрации измеряется CUDA-событиями. Копирования и весь цикл от H2D до D2H измеряются CPU-таймером. После прогрева берётся медиана десяти проходов. Декодирование PNG, grayscale, выделение памяти и сохранение PNG происходят вне измеряемого цикла.

В таблице приведено время фильтрации в миллисекундах. Скалярный `shared` замерен со сборкой `LAB3_SHARED_BASE=ON`, остальные столбцы — со сборкой `OFF`. Ускорение рассчитано относительно `global` на том же входе и блоке.

| Блок | Изображение | `global` | Shared scalar | Shared `uchar4` | `window` | Лучший режим и ускорение |
| --- | --- | --- | --- | --- | --- | --- |
| `16×8` | `513×319` | 0.047552 | 0.048320 | 0.048032 | 0.046928 | `window`, 1.01× |
| `16×8` | `1921×1081` | 0.067872 | 0.077440 | 0.062128 | 0.060272 | `window`, 1.13× |
| `16×8` | `4097×2161` | 0.139984 | 0.189296 | 0.143520 | 0.104544 | `window`, 1.34× |
| `32×8` | `513×319` | 0.049952 | 0.048880 | 0.043152 | 0.047712 | Shared `uchar4`, 1.16× |
| `32×8` | `1921×1081` | 0.066656 | 0.081200 | 0.063696 | 0.060176 | `window`, 1.11× |
| `32×8` | `4097×2161` | 0.140176 | 0.198464 | 0.143376 | 0.106368 | `window`, 1.32× |

Отдельные запуски на исходном PNG `512×512` с блоком `16×8`.

| Ядро | H2D, мс | Фильтрация, мс | D2H, мс | Полный цикл, мс |
| --- | --- | --- | --- | --- |
| `GlobalSobel` | 0.07685 | 0.055392 | 0.09070 | 0.29255 |
| `ScalarTile` | 0.06655 | 0.048656 | 0.08280 | 0.24415 |
| `VectorTile` | 0.06480 | 0.046000 | 0.07525 | 0.23255 |
| `WindowSobel` | 0.06505 | 0.046688 | 0.07950 | 0.23860 |

## Профилирование и оптимизация

Базовый shared-вариант загружает весь тайл с halo в линейном цикле. Скомпилируйте его с `-DLAB3_SHARED_BASE=ON`. У рабочего `shared` один поток вычисляет четыре соседних пикселя. Блок `16×8` даёт участок выхода `64×8`. Слева и справа выделено по одному слову `uchar4`, из которого нужен ближайший пиксель halo. Верхняя и нижняя строки содержат также углы.

```text
          левая группа     результат 64×8       правая группа
верх      [  4 байта  ][      halo         ][  4 байта  ]
8 строк   [   halo   ][ 64 пикселя строки ][    halo   ]
низ       [  4 байта  ][      halo         ][  4 байта  ]
```

Шаг строки округлён до четырёх байт. `cudaMalloc` выравнивает начало буфера, а горизонтальные смещения кратны четырём. Поэтому загрузки и записи через `uchar4` имеют корректное выравнивание. Скользящее окно переиспользует вертикальные суммы столбцов при переходе к следующему пикселю. `window` использует ту же арифметику и векторные загрузки напрямую из global memory. [Рекомендации NVIDIA по векторному доступу](https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/)

В PTX, сгенерированном `nvcc` для `compute_75`, в `VectorTile` и `WindowSobel` есть `ld.global.v4.u8` и `st.global.v4.u8`. Скалярный baseline использует `ld.global.u8` и `st.global.u8`.

В последнем прогоне 14 декабря 2026 года на RTX 4060 Ti с драйвером Windows 621.47 все четыре запуска Nsight Compute 2026.4.1.0 завершились с `ERR_NVGPUCTRPERM`. Данные о транзакциях, кэше и задержках ещё предстоит снять. Для запуска из WSL2 доступ к аппаратным счётчикам включается на хосте Windows в панели управления NVIDIA. [Требования Nsight Compute](https://docs.nvidia.com/nsight-compute/ReleaseNotes/topics/system-requirements.html) · [Руководство Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)

После сборки вариантов из раздела «Полный запуск» профиль на одном входе можно получить следующей командой. Для `GlobalSobel` и `WindowSobel` используйте сборку `OFF` с режимами `global` и `window`. Для `ScalarTile` используйте сборку `ON` с режимом `shared`.

```bash
ncu --section MemoryWorkloadAnalysis --section SchedulerStats --section LaunchStats \
  --kernel-name 'regex:VectorTile' --launch-skip 1 --launch-count 1 \
  --export build/VectorTile-profile ./build/block-16-OFF/submission \
  --input data/astronaut.png --output build/profile.png --mode shared
```

## Выводы

На `4097×2161` скользящее окно с блоком `16×8` снизило время фильтрации с 0.140 до 0.105 мс. Shared с `uchar4` опередил скалярный shared на всех проверенных конфигурациях, а на самом большом входе всё ещё уступил `global`.

У Собеля соседние потоки читают перекрывающиеся окна `3×3`, и эти данные может переиспользовать аппаратный кэш. Shared добавляет работу по загрузке halo и блочный барьер. В матричном умножении элементы тайла участвуют во множестве произведений, поэтому затраты на загрузку и синхронизацию распределяются на большее число вычислений. Чтобы измерить вклад этих факторов в Собеле, нужны аппаратные счётчики.

## Воспроизводимость

### Данные

Фотография Эйлин Коллинз взята из scikit-image, источник NASA, public domain. Для замеров скрипт масштабирует один RGB-источник до `513×319`, `1921×1081` и `4097×2161`. [Источник фотографии](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut)

### Полный запуск

```bash
python3 -m pip install numpy pillow scipy
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target submission
python3 tests/check.py
for bx in 16 32; do
  for baseline in OFF ON; do
    dir="build/block-$bx-$baseline"
    cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release \
      -DLAB3_BLOCK_X="$bx" -DLAB3_SHARED_BASE="$baseline"
    cmake --build "$dir" --target submission
    python3 tests/check.py "$dir/submission" --bench
  done
done
```
