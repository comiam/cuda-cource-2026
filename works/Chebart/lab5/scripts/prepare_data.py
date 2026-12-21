"""Деление официального CIFAR-100 и подготовка малых выборок для проверок."""

import argparse
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

RECORD_BYTES = 3074
SEED = 42


def print_statistics(records: NDArray[np.uint8]) -> None:
    values = np.arange(256, dtype=np.float64) / 255.0
    for channel, name in enumerate("RGB"):
        start = 2 + channel * 1024
        pixels = records[:, start : start + 1024].ravel()
        histogram = np.bincount(pixels, minlength=256)
        mean = (histogram @ values) / pixels.size
        variance = (histogram @ np.square(values - mean)) / pixels.size
        print(f"{name} mean={mean:.8f} std={np.sqrt(variance):.8f}")


def split_data(source: Path, destination: Path) -> None:
    training = np.fromfile(source / "train.bin", dtype=np.uint8).reshape(-1, RECORD_BYTES)
    if training.shape[0] != 50_000 or (source / "test.bin").stat().st_size != 10_000 * RECORD_BYTES:
        raise ValueError("Ожидаются официальные train.bin и test.bin CIFAR-100")

    random = np.random.default_rng(SEED)
    is_validation = np.zeros(50_000, dtype=bool)
    overfit_indices = []
    for label in range(100):
        indices = np.flatnonzero(training[:, 1] == label)
        shuffled = random.permutation(indices)
        is_validation[shuffled[:50]] = True
        if label < 16:
            overfit_indices.extend(shuffled[50:52])

    train_split = training[~is_validation]
    train_split.tofile(destination / "train.bin")
    training[is_validation].tofile(destination / "validation.bin")
    training[overfit_indices].tofile(destination / "overfit.bin")
    train_split[:1024].tofile(destination / "profile.bin")
    print_statistics(train_split)


def synthetic(
    labels: list[int], repetitions: int, kind: str, random: np.random.Generator
) -> NDArray[np.uint8]:
    records = np.empty((len(labels) * repetitions, RECORD_BYTES), dtype=np.uint8)
    colors = np.array([[230, 40, 30], [20, 230, 60], [40, 30, 230], [220, 220, 40]], dtype=np.int16)

    for position, label in enumerate(labels):
        for repeat in range(repetitions):
            idx = position * repetitions + repeat
            noise = random.integers(-20, 21, size=(3, 32, 32), dtype=np.int16)
            if kind == "color":
                pixels = noise + colors[position, :, None, None]
            else:
                pixels = noise + 65
                row, col = divmod(position, 2)
                rows = slice(4 + row * 16, 12 + row * 16)
                # Метка сохраняется, если при обучении окно отражается.
                if col == 0:
                    pixels[:, rows, 11:21] += 160
                else:
                    pixels[:, rows, 3:10] += 160
                    pixels[:, rows, 22:29] += 160

            records[idx, 0] = label % 20
            records[idx, 1] = label
            records[idx, 2:] = np.clip(pixels, 0, 255).astype(np.uint8).ravel()

    return random.permutation(records, axis=0)


def make_synthetic(destination: Path) -> None:
    random = np.random.default_rng(SEED)
    cases = [("color", [2, 17, 40, 96]), ("patch", [7, 18, 60, 99])]
    for kind, labels in cases:
        folder = destination / kind
        folder.mkdir(exist_ok=True)
        training = synthetic(labels=labels, repetitions=13, kind=kind, random=random)
        test = synthetic(labels=labels, repetitions=5, kind=kind, random=random)
        training.tofile(folder / "train.bin")
        test.tofile(folder / "test.bin")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.source is None:
        make_synthetic(args.output)
    else:
        split_data(args.source, args.output)


if __name__ == "__main__":
    main()
