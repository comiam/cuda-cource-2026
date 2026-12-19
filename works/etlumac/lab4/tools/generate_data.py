#!/usr/bin/env python3
"""Генерирует train/val/test файлы точек (x, sin(x)) для Lab 4.

Формат файла — как ожидает submission: по одной паре "x y" на строку для
train.txt, по одному x на строку для val_x.txt/test_x.txt (эти файлы нужны,
чтобы прогнать submission в режиме eval и сравнить с настоящими y самим,
отдельно, при подсчёте train/val/test MSE для отчёта).

Используется только для подготовки данных к обучению/проверке. Сама сеть
(submission) этот скрипт не запускает и от него не зависит.

Пример запуска (воспроизводимо благодаря --seed):
    python3 tools/generate_data.py --out-dir data_generated --seed 42

Параметры разбиения и размер выборки — в README.md, разделе
"Воспроизводимость".
"""

import argparse
import math
import os
import random


def generate_points(n, seed):
    rng = random.Random(seed)
    points = []
    for _ in range(n):
        x = rng.uniform(-math.pi, math.pi)
        y = math.sin(x)
        points.append((x, y))
    return points


def write_pairs(path, points):
    with open(path, "w") as f:
        for x, y in points:
            f.write(f"{x:.9g} {y:.9g}\n")


def write_singles(path, points):
    with open(path, "w") as f:
        for x, _ in points:
            f.write(f"{x:.9g}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        default="data_generated",
        help="куда писать файлы (по умолчанию ./data_generated)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="seed генератора случайных чисел (по умолчанию 42)"
    )
    parser.add_argument("--n-train", type=int, default=2000)
    parser.add_argument("--n-val", type=int, default=300)
    parser.add_argument("--n-test", type=int, default=300)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Разные смещения seed для train/val/test, чтобы выборки не совпадали
    # по точкам, но весь процесс оставался воспроизводимым по одному числу.
    train = generate_points(args.n_train, args.seed)
    val = generate_points(args.n_val, args.seed + 1)
    test = generate_points(args.n_test, args.seed + 2)

    write_pairs(os.path.join(args.out_dir, "train.txt"), train)
    # val.txt — с y, для своих проверок; val_x.txt — без y, его и
    # скармливаем submission в режиме eval.
    write_pairs(os.path.join(args.out_dir, "val.txt"), val)
    write_singles(os.path.join(args.out_dir, "val_x.txt"), val)
    write_pairs(os.path.join(args.out_dir, "test.txt"), test)
    write_singles(os.path.join(args.out_dir, "test_x.txt"), test)

    print(
        f"Готово: {args.out_dir}/train.txt ({args.n_train} точек), "
        f"val.txt/val_x.txt ({args.n_val}), "
        f"test.txt/test_x.txt ({args.n_test}), seed={args.seed}"
    )


if __name__ == "__main__":
    main()
