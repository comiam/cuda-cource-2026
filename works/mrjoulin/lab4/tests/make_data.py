"""Writes the train/val/test split for y = sin(x) on [-pi, pi] into data/.

train: 1000 points, x uniform (NumPy default_rng, seed 2026);
val:   200 points, x uniform (seed 2027), used to choose hyperparameters;
test:  1000 points on a uniform grid with half-step offset, never equal to a
       training or validation x. test.txt has only x, test_labels.txt has x y.
"""

import argparse
from pathlib import Path

import numpy as np


def write(path: Path, *columns: np.ndarray) -> None:
    rows = np.column_stack(columns)
    np.savetxt(path, rows, fmt="%.9g")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent.parent / "data")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    x_train = np.random.default_rng(2026).uniform(-np.pi, np.pi, 1000).astype(np.float32)
    x_val = np.random.default_rng(2027).uniform(-np.pi, np.pi, 200).astype(np.float32)
    step = 2 * np.pi / 1000
    x_test = (-np.pi + step * (np.arange(1000) + 0.5)).astype(np.float32)
    assert not set(x_test) & (set(x_train) | set(x_val)), "test points overlap training data"

    write(args.out / "train.txt", x_train, np.sin(x_train))
    write(args.out / "val.txt", x_val, np.sin(x_val))
    write(args.out / "test.txt", x_test)
    write(args.out / "test_labels.txt", x_test, np.sin(x_test))
    print(f"wrote train={x_train.size} val={x_val.size} test={x_test.size} to {args.out}")


if __name__ == "__main__":
    main()
