#!/usr/bin/env python3
"""Create deterministic train, validation and test samples for sin(x)."""

import argparse
import math
import random
from pathlib import Path

PI = math.pi


def write_pairs(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8") as file:
        for x, y in rows:
            file.write(f"{x:.9g} {y:.9g}\n")


def write_values(path: Path, values) -> None:
    with path.open("w", encoding="utf-8") as file:
        for value in values:
            file.write(f"{value:.9g}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--train", type=int, default=1000)
    parser.add_argument("--validation", type=int, default=200)
    parser.add_argument("--test", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    if min(args.train, args.validation, args.test) <= 0:
        parser.error("all dataset sizes must be positive")

    args.output.mkdir(parents=True, exist_ok=True)
    train_rng = random.Random(args.seed)
    val_rng = random.Random(args.seed + 1)

    train_x = [train_rng.uniform(-PI, PI) for _ in range(args.train)]
    val_x = [val_rng.uniform(-PI, PI) for _ in range(args.validation)]
    test_x = [-PI + (index + 0.5) * (2.0 * PI / args.test) for index in range(args.test)]
    if set(train_x) & set(val_x):
        raise RuntimeError("train and validation points overlap")
    if set(test_x) & (set(train_x) | set(val_x)):
        raise RuntimeError("test points overlap with train or validation points")

    write_pairs(args.output / "train.txt", ((x, math.sin(x)) for x in train_x))
    write_pairs(args.output / "val.txt", ((x, math.sin(x)) for x in val_x))
    write_values(args.output / "test.txt", test_x)
    write_pairs(args.output / "test_labels.txt", ((x, math.sin(x)) for x in test_x))

    print(
        f"created train={len(train_x)} validation={len(val_x)} test={len(test_x)} in {args.output}"
    )


if __name__ == "__main__":
    main()
