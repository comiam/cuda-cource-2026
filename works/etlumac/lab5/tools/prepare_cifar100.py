#!/usr/bin/env python3
"""Готовит данные CIFAR-100 в бинарном формате, который ждёт submission
(3074 байта на запись: coarse-метка, fine-метка, затем R/G/B по 1024 байта).

Официальный "cifar-100-python" архив уже хранит данные построчно именно в
таком порядке каналов (data[i] — массив из 3072 байт: 1024 R, 1024 G, 1024 B),
так что конвертация — это просто склейка двух байт меток и этой строки.

Использование:
    python3 tools/prepare_cifar100.py --out-dir data/ --val-fraction 0.1

Результат (относительно --out-dir):
    train.bin  — обучающая часть (после выделения validation)
    val.bin    — validation (для подбора гиперпараметров, не для отчёта по test)
    test.bin   — официальный test, для итоговой оценки

Скрипт не входит в submission (его не собирает CMake и не запускает
раннер) — это вспомогательный инструмент для подготовки данных, как и
допускает FOLDER_STRUCTURE.md ("data/ — небольшие примеры"; сами файлы
train.bin/val.bin/test.bin в Git не кладутся, см. README).
"""

import argparse
import pickle
import random
import tarfile
import urllib.request
from pathlib import Path

CIFAR100_URL = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"
RECORD_BYTES = 3074


def download_and_extract(dest_dir: Path) -> Path:
    archive_path = dest_dir / "cifar-100-python.tar.gz"
    extracted_dir = dest_dir / "cifar-100-python"
    if extracted_dir.exists():
        return extracted_dir

    dest_dir.mkdir(parents=True, exist_ok=True)
    if not archive_path.exists():
        print(f"Скачиваю {CIFAR100_URL} ...")
        urllib.request.urlretrieve(CIFAR100_URL, archive_path)

    print("Распаковываю ...")
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(dest_dir)
    return extracted_dir


def load_split(pickle_path: Path):
    with open(pickle_path, "rb") as f:
        d = pickle.load(f, encoding="bytes")
    data = d[b"data"]  # (N, 3072) uint8, порядок R(1024) G(1024) B(1024)
    fine_labels = d[b"fine_labels"]
    coarse_labels = d[b"coarse_labels"]
    return data, coarse_labels, fine_labels


def write_records(path: Path, data, coarse_labels, fine_labels, indices):
    with open(path, "wb") as f:
        for i in indices:
            f.write(bytes([coarse_labels[i] & 0xFF, fine_labels[i] & 0xFF]))
            f.write(data[i].tobytes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="должен совпадать с config::kSeed в README/коде",
    )
    args = parser.parse_args()

    extracted = download_and_extract(args.out_dir / "_download")
    train_data, train_coarse, train_fine = load_split(extracted / "train")
    test_data, test_coarse, test_fine = load_split(extracted / "test")

    n_train_total = len(train_fine)
    indices = list(range(n_train_total))
    random.Random(args.seed).shuffle(indices)
    n_val = int(n_train_total * args.val_fraction)
    val_indices = sorted(indices[:n_val])
    train_indices = sorted(indices[n_val:])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_records(
        args.out_dir / "train.bin", train_data, train_coarse, train_fine, train_indices
    )
    write_records(
        args.out_dir / "val.bin", train_data, train_coarse, train_fine, val_indices
    )
    write_records(
        args.out_dir / "test.bin",
        test_data,
        test_coarse,
        test_fine,
        range(len(test_fine)),
        )

    print(f"train.bin: {len(train_indices)} записей")
    print(f"val.bin:   {len(val_indices)} записей")
    print(f"test.bin:  {len(test_fine)} записей")
    for name in ("train.bin", "val.bin", "test.bin"):
        size = (args.out_dir / name).stat().st_size
        assert size % RECORD_BYTES == 0, f"{name}: размер не кратен {RECORD_BYTES}"


if __name__ == "__main__":
    main()