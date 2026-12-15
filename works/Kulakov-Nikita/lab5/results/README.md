# Результаты измерений

Все численные значения ниже получены из журналов запусков.

## Проверки

Автоматические тесты завершились с 0 ошибок. [Журнал](check.log).

## Обучение CIFAR-100

| mode | checkpoint_epoch | train_loss | train_accuracy | val_loss | val_accuracy | test_loss | test_accuracy | training_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CUDA | 21 | 1.34704 | 0.6172 | 2.81286 | 0.3534 | 2.79894 | 0.3634 | 73781.8 |
| PyTorch | 24 | 1.2176930556615193 | 0.6571777777777777 | 2.7925177368164062 | 0.3674 | 2.779750313949585 | 0.3734 | 299951.6018938739 |

Обе реализации превысили baseline случайного угадывания на validation.

## Профилирование и оптимизация

| mode | median_step_ms | transfer_ms | forward_ms | backward_ms | update_ms | buffers_bytes | process_delta_bytes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| separate | 1.40739 | 0.129094 | 0.443954 | 0.821004 | 0.0502603 | 12709552 | 27262976 |
| fused | 1.40184 | 0.149979 | 0.432649 | 0.789355 | 0.0498955 | 12709552 | 23068672 |

| mode | mean_affine_ms |
| --- | --- |
| separate | 0.00868528 |
| fused | 0.00492768 |

Ускорение bias + ReLU: **1.763×**; полного шага: **1.004×**.

Наиболее длительная измеренная GPU-стадия fused-варианта: `backward_ms`.

Размер буферов не включает служебные выделения библиотек и CUDA-контекст. process_delta_bytes — изменение свободной памяти GPU за запуск варианта, а не точный пик.

## Scan

- `compaction n=1 mean_ms=0.188779`
- `compaction n=127 mean_ms=0.210965`
- `compaction n=128 mean_ms=0.200582`
- `compaction n=129 mean_ms=0.223024`
- `compaction n=1027 mean_ms=0.223338`
- `compaction n=50003 mean_ms=0.34349`
- `compaction n=1000003 mean_ms=2.51987`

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
