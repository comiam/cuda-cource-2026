# Lab 5 — AlexNet-style CNN на CIFAR-100

## Описание

Сеть обучается с нуля на 100 классов. Тензоры хранятся как NCHW, FP32. Узкие слои снижают объём активаций для короткой проверки. Три линейных слоя реализованы через cuDNN как свёртки `1×1` над тензором `N×F×1×1`.

| Слой | Выход на объект |
| --- | --- |
| Вход | `3×32×32` |
| Conv `3×3`, ReLU, pool `2×2` | `16×16×16` |
| Conv `3×3`, ReLU, pool `2×2` | `24×8×8` |
| Conv `3×3`, ReLU | `32×8×8` |
| Conv `3×3`, ReLU | `32×8×8` |
| Conv `3×3`, ReLU, pool `2×2` | `32×4×4` |
| Flatten, Linear, LayerNorm, ReLU | `512 → 128` |
| Linear, ReLU | `128 → 96` |
| Linear | `96 → 100` |

cuDNN выполняет свёртки, max pooling и их backward. `CUDNN_FMA_MATH` задаёт вычисления FP32. Свои ядра выполняют ReLU, добавление bias, LayerNorm, softmax/cross-entropy, обновление Adam и Scan. [API свёрток cuDNN](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-cnn-library.html)

LayerNorm нормализует 128 признаков одного объекта. Дисперсия делится на 128, `epsilon=1e-5`. Backward использует среднее и обратное стандартное отклонение, считает `dx`, `dgamma`, `dbeta`. Для softmax максимум строки вычитается перед `exp`. Loss берётся из логитов как `max − logit[label] + log(sum(exp(logit − max)))`. Градиент равен `(p − one_hot) / n`, `n` — фактический размер батча.

## Окружение

Проверки и замеры выполнены 13 декабря 2026 года на NVIDIA GeForce RTX 4060 Ti (16 ГиБ) в Linux x86_64 под WSL2. Драйвер Windows 610.88, CUDA Toolkit 12.8 (`nvcc` 12.8.93), GCC 13.3.0, CMake 3.28.3, cuDNN 9.29.0.40. Сборка Release для `sm_89` (`-DCMAKE_CUDA_ARCHITECTURES=89`), эталоны NumPy 2.5.5 и PyTorch 2.11.0+cu128.

## Компиляция

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target submission probe
```

Для отдельной установки cuDNN задайте `CUDNN_ROOT`.

## Запуск

```bash
./build/submission --help
./build/submission --mode train --input build/data/train.bin --output build/data/model.ckpt
./build/submission --input build/data/test.bin --output build/test-predictions.txt \
  --errors build/test-errors.txt
```

`eval` — режим по умолчанию. Вход — штатные 3074-байтовые записи CIFAR-100. `model.ckpt` загружается рядом с входом. Результат — один класс `0`–`99` на строку. В режиме `eval` параметр `--errors FILE` дополнительно сохраняет индексы ошибок с нуля в порядке входа. Программа проверяет оба поля меток и формат чекпоинта. При совпадении пути вывода с входом или загруженными весами, включая ссылки, возвращается `1` до записи.

`--batch N` задаёт размер батча от 1 до 128, по умолчанию 32. При обучении `--epochs N` задаёт положительное число эпох. Автоматический выбор описан в разделе «Параметры обучения».

## Проверка корректности

`probe` отдаёт значения и градиенты LayerNorm, cross-entropy, логиты, активации после нормализации и градиенты всех параметров на малом батче. `check.py` сравнивает их с той же архитектурой PyTorch на одинаковых входах и весах. Для собственных операций и выбранных параметров проверяются конечные разности. Для полного шага допуск `atol=3e-4` и `rtol` до `3e-3`. Опция `--train` запускает обучение и оценку на двух синтетических файлах и проверяет порядок списка ошибок и защиту входа от перезаписи через ссылки. [Проверки](tests/check.py) · [Библиотечная модель](tests/reference.py)

В Scan сначала считаются exclusive prefix и суммы блоков. Рекурсия запускает те же ядра для сумм блоков, затем GPU распространяет смещения и выполняет scatter. Длина равна последнему префиксу плюс последний элемент маски. Проверяются пустая маска, все нули, все единицы и случайная длина 70019, которой требуется больше двух уровней. Эталон — `np.flatnonzero`.

На GPU LayerNorm, cross-entropy, активации и градиенты всей сети уложились в допуски относительно PyTorch. Для четырёх масок Scan совпали все индексы с NumPy, включая 34 996 индексов из 70 019 позиций. При обучении на 101 синтетическом изображении за 90 эпох сеть дала 27 из 27 правильных ответов на отложенных изображениях при loss `8.78616e-7`. Константный прогноз ошибся на 20 изображениях из 27.

## Результаты

В `train` выводятся train loss, accuracy и общее время. Те же loss и accuracy для validation и test выводит `eval` на сохранённом чекпоинте. Scan/compaction измеряются отдельно событиями CUDA, поле `scan_ms` содержит медиану десяти проходов после прогрева. Суммарно 117372 обучаемых параметра дают 469500 байт вместе с заголовком и контрольной суммой. В VRAM хранятся активации одного батча, параметры и моменты Adam, временные градиенты и общий workspace cuDNN.

Полный запуск на CIFAR-100 использовал 45 000 изображений для обучения, 5000 для validation и 10 000 для test. Обе реализации обучались на GPU 20 эпох с батчем 32 и одинаковыми начальными весами. У нашей сети train loss за это время снизился с 4.16125 до 1.23614.

| Набор | Loss CUDA/cuDNN | Top-1 CUDA/cuDNN | Loss PyTorch | Top-1 PyTorch |
| --- | --- | --- | --- | --- |
| Train, эпоха 20 | 1.23614 | 64.81% | 1.19019 | 66.17% |
| Validation | 3.08020 | 34.30% | 3.16090 | 34.64% |
| Test | 3.08280 | 34.87% | 3.17364 | 34.38% |

У CUDA/cuDNN на validation было 3285 ошибок, медиана Scan с compaction — 0.008192 мс. На test было 6513 ошибок, медиана — 0.009184 мс. Таймер собственного цикла обучения показал 49.403 с. Таймер PyTorch показал 81.354 с и включает validation после каждой эпохи. [Код эталонного обучения](tests/reference.py)

При повторном обучении на тех же данных с драйвером Windows 621.47 полный цикл из 20 эпох занял 50.638 с. Train loss и accuracy последней эпохи совпали с первым прогоном с точностью вывода.

## Профилирование и оптимизация

Исходный `ScalarInput` нормализует один байт за поток. Оптимизированный `VectorInput` читает `uchar4`, преобразует его и пишет `float4`. Оба буфера выделены через `cudaMalloc`. Число входных байтов всегда кратно четырём, потому что на изображение приходится 3072 байта. CPU собирает батч без нормализации, переносится только сырой RGB и метки. Подготовка всех временных буферов выполняется перед обучением. Вывод метрик в конце эпохи синхронизирует GPU. [Векторный доступ NVIDIA](https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/)

PTX для `compute_75` содержит `ld.global.v4.u8` и `st.global.v4.f32` в `VectorInput`. В `ScalarInput` сгенерированы `ld.global.u8` и `st.global.f32`.

Обычные запуски на одном `tiny.bin` из 128 изображений, 3 эпохи по 4 шага. Среднее время шага рассчитано как `training_ms / 12`, включая накладные расходы цикла.

| Подготовка входа | Обучение, мс | В среднем на шаг, мс | Top-1 на validation |
| --- | --- | --- | --- |
| `ScalarInput` | 161.702 | 13.475 | 1.34% |
| `VectorInput` | 149.991 | 12.499 | 1.34% |

Векторная распаковка сократила время всего прогона на 7.24%. Train loss последней эпохи (4.33241), validation loss (4.72145) и число ошибок на validation (4933) совпали с точностью вывода.

### Трассы Nsight Systems

14 декабря 2026 года Nsight Systems 2025.6.3.541 записал два прогона на RTX 4060 Ti под WSL2 с драйвером Windows 621.47 и CUDA Toolkit 12.8. В каждой трассе 12 шагов на одном `tiny.bin` при батче 32. Время операций GPU суммируется за запуск, если в строке явно не указано среднее. В строках forward и backward учтены ядра cuDNN с определимой по имени фазой. [Отчёты Nsight Systems](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html)

| Измерение | `ScalarInput` | `VectorInput` |
| --- | --- | --- |
| H2D на GPU, мс | 0.153496 | 0.157175 |
| D2H на GPU, мс | 0.041407 | 0.041983 |
| Распаковка на GPU, мкс на вызов | 1.549 | 1.243 |
| Свёртки и pooling cuDNN, forward, мс | 1.146 | 1.210 |
| Градиенты и pooling cuDNN, backward, мс | 6.150 | 6.751 |
| `NormRows` и `SoftmaxLoss`, мс | 0.080 | 0.084 |
| `AdamMap`, мс | 0.053 | 0.055 |
| Все ядра cuDNN, мс | 8.513 | 9.241 |
| Все CUDA-ядра, мс | 9.064 | 9.813 |
| Полный шаг по `training_ms / 12`, мс | 17.990 | 17.413 |

Векторное ядро распаковки заняло на 19.8% меньше времени, а средний полный шаг в этих трассах — на 3.2% меньше. Train loss и accuracy совпали с точностью вывода во всех трёх эпохах. Около 94% суммарной длительности ядер GPU приходится на cuDNN. Два самых длительных вида ядер градиента фильтра занимают 42–44%. Распаковка составляет около 0.2% времени ядер, поэтому ускорение этой операции даёт ограниченный выигрыш за весь шаг.

Два запуска Nsight Compute 2026.4.1.0 для `ScalarInput` и `VectorInput` завершились с `ERR_NVGPUCTRPERM`. Длительности ядер получены из Nsight Systems. Аппаратные счётчики обращений к памяти ещё предстоит снять. [Ошибка доступа NVIDIA](https://developer.nvidia.com/ERR_NVGPUCTRPERM)

### Замер VRAM

В первом полном обучении `nvidia-smi` измерял занятую память всей карты каждые 200 мс. Пик составил 1616 МиБ при 1374 МиБ до обучения. При повторном полном запуске опрос с тем же интервалом дал ноль числовых замеров для PID `submission`. Пик VRAM процесса и соблюдение лимита 512 МиБ ещё предстоит проверить. NVIDIA документирует ограничение запросов активных вычислительных процессов через NVML в WSL2. [Ограничения CUDA в WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html#features-not-yet-supported)

```bash
cmake -S . -B build/scalar -DCMAKE_BUILD_TYPE=Release -DLAB5_VECTOR_INPUT=OFF
cmake --build build/scalar --target submission
for variant in build/scalar build; do
  label="$(basename "$variant")"
  nsys profile --trace=cuda,cudnn --sample=none --cpuctxsw=none --stats=true \
    -o "build/lab5-$label" \
    "$variant/submission" --mode train --epochs 3 --input build/data/tiny.bin \
    --output "build/lab5-$label.ckpt"
  kernel=VectorInput
  if [[ "$variant" == build/scalar ]]; then kernel=ScalarInput; fi
  ncu --section MemoryWorkloadAnalysis --section SchedulerStats --section LaunchStats \
    --kernel-name "regex:$kernel" --launch-skip 1 --launch-count 1 \
    --export "build/lab5-$label-compute" "$variant/submission" --mode train \
    --epochs 1 --input build/data/tiny.bin --output "build/lab5-$label-compute.ckpt"
done
```

### CUDA Graphs для одного батча

Чтобы сократить накладные расходы на запуск множества операций, в сборке с `-DLAB5_GRAPHS=ON` можно повторять прямой и обратный проходы одним вызовом `cudaGraphLaunch`. Графы по умолчанию выключены. Замеры выше получены с прямыми запусками. [CUDA Graphs у NVIDIA](https://developer.nvidia.com/blog/cuda-graphs/)

В первой эпохе сеть обучается обычным способом на всех размерах батча. Затем для полного и неполного батчей записываются отдельные графы. Перед запуском CPU обновляет пиксели и метки в тех же буферах. В графе выполняются нормализация входа, forward, loss и backward. После него вызывается Adam с текущими `lr` и поправками моментов. [Цикл обучения](src/network.cpp) · [Захват и повтор](include/training_graph.h)

После обычной сборки с `probe` можно проверить совпадение весов на 37 синтетических изображениях. При батче 16 в каждой эпохе размеры батчей равны 16, 16 и 5. За шесть эпох ожидается 15 запусков графов. Для замера на `tiny.bin` подготовьте данные по разделу «Полный запуск». В `training_ms` входит стоимость захвата и создания графов.

```bash
cmake -S . -B build/graph -DCMAKE_BUILD_TYPE=Release -DLAB5_GRAPHS=ON
cmake --build build/graph --target submission
python3 tests/check.py --graph-binary build/graph/submission
for dir in build build/graph; do
  "$dir/submission" --mode train --input build/data/tiny.bin --batch 32 --epochs 20 \
    --output "$dir/compare.ckpt"
done
```

## Выводы

Точность двух реализаций на test различалась на 0.49 процентного пункта. У обеих точность на обучающих изображениях примерно на 30 пунктов выше, чем на тестовых. Векторная загрузка обрабатывает четыре байта за одну инструкцию чтения и сохраняет качество в коротком тесте. Компактные каналы и батч 32 ограничивают объём промежуточных тензоров, а размер workspace зависит от GPU и версии cuDNN.

## Воспроизводимость

### Данные

Берётся официальный бинарный CIFAR-100. MD5 архива — `03b5dce01913d631647c71ecec9e9cb8`. Сохранённый архив с этой суммой можно повторно передать в `tests/prepare_data.py`. Из 50000 train-записей с seed 42 выделяются 5000 для validation. Официальные 10000 test-записей сохраняются отдельно. Нормализация фиксирована `2 * pixel / 255 − 1`. [Источник CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html)

### Параметры обучения

Seed `42`, батч 32. Последний неполный батч обрабатывается с его фактическим размером. Adam использует `β₁=0.9`, `β₂=0.999`, `epsilon=1e-8`, коррекцию смещения обоих моментов и learning rate `0.002 → 0.001 → 0.0004` на половине и на 80% эпох. По умолчанию 20 эпох для входов свыше 4096 объектов. Для малого набора число эпох равно `clamp(1600 / ceil(N / batch), 16, 90)` с целочисленным делением. `--epochs` задаёт число эпох явно.

### Загрузка весов

`train` сохраняет один файл с версией формата и массивом FP32-параметров. `eval` читает `model.ckpt` из директории файла данных. Для оценки варианта из профиля скопируйте выбранный чекпоинт в отдельную директорию с validation-файлом под именем `model.ckpt`.

### Полный запуск

```bash
python3 -m pip install numpy torch
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target submission probe
python3 tests/check.py --train
curl -fL --retry 4 https://cave.cs.toronto.edu/kriz/cifar-100-binary.tar.gz -o build/cifar-100.tar.gz &&
  printf '%s\n' '03b5dce01913d631647c71ecec9e9cb8  build/cifar-100.tar.gz' | md5sum -c &&
  python3 tests/prepare_data.py build/cifar-100.tar.gz build/data
./build/submission --mode train --input build/data/train.bin --output build/data/model.ckpt
./build/submission --input build/data/val.bin --output build/val-predictions.txt
./build/submission --input build/data/test.bin --output build/test-predictions.txt --errors build/errors.txt
python3 tests/reference.py build/data --probe build/probe
```
