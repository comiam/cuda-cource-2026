# Исходный GPU-прогон

Замеры относятся к исходному режиму SGD (LR 0,025, 30 эпох). Обе реализации вышли на 1% test top‑1.

## Проверки

Автоматические тесты завершились с 0 ошибок. [Журнал](check.log).

## Обучение CIFAR-100

| mode | epoch | train_loss | train_accuracy | val_loss | val_accuracy | test_loss | test_accuracy | training_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CUDA | 30 | 4.60586 | 0.00851111 | 4.60519 | 0.01 | 4.60519 | 0.01 | 154996 |
| PyTorch | 30 | 4.605871418084039 | 0.008466666666666667 | 4.605183242797851 | 0.01 | 4.60518321762085 | 0.01 | 362686.4551990293 |

## Профилирование и оптимизация

| mode | median_step_ms | transfer_ms | forward_ms | backward_ms | update_ms | buffers_bytes | process_delta_bytes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| separate | 2.43109 | 0.316881 | 0.482679 | 0.816094 | 0.0444416 | 12709552 | 27262976 |
| fused | 1.62905 | 1.36564 | 0.271493 | 0.496169 | 0.0417557 | 12709552 | 23068672 |

| mode | mean_affine_ms |
| --- | --- |
| separate | 0.0088224 |
| fused | 0.00496592 |

Ускорение bias + ReLU: **1.777×**; полного шага: **1.492×**.

В синхронизированном микробенчмарке fused-варианта перенос занял 1,366 мс на шаг. В полном тренировочном прогоне самой длительной измеренной стадией был backward.

Размер буферов не включает служебные выделения библиотек и CUDA-контекст. process_delta_bytes — изменение свободной памяти GPU за запуск варианта, а не точный пик.

## Scan

- `compaction n=1 mean_ms=1.02989`
- `compaction n=127 mean_ms=1.93659`
- `compaction n=128 mean_ms=2.61541`
- `compaction n=129 mean_ms=2.80231`
- `compaction n=1027 mean_ms=2.02333`
- `compaction n=50003 mean_ms=0.387603`
- `compaction n=1000003 mean_ms=2.74888`

## Артефакты

- [environment.txt](environment.txt)
- [check.log](check.log)
- [bench.csv](bench.csv)
- [affine.csv](affine.csv)
- [train.log](train.log)
- [eval.log](eval.log)
- [reference.log](reference.log)
- [profile.log](profile.log)
- [nsys.txt](nsys.txt)
