import argparse
import tarfile
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Split the official CIFAR-100 binary archive")
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.archive) as archive:
        train = np.frombuffer(archive.extractfile("cifar-100-binary/train.bin").read(), np.uint8)
        test = np.frombuffer(archive.extractfile("cifar-100-binary/test.bin").read(), np.uint8)
    train = train.reshape(50_000, 3074)
    test = test.reshape(10_000, 3074)
    order = np.random.default_rng(42).permutation(len(train))
    train[order[5_000:]].tofile(args.output / "train.bin")
    train[order[:5_000]].tofile(args.output / "val.bin")
    train[order[5_000:5_128]].tofile(args.output / "tiny.bin")
    test.tofile(args.output / "test.bin")


if __name__ == "__main__":
    main()
