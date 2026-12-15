"""GPU numerical checks, CLI contract and small-set training."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def run(*args, code=0):
    proc = subprocess.run([str(a) for a in args], text=True, capture_output=True)
    print(proc.stdout, end="")
    print(proc.stderr, end="")
    if proc.returncode != code:
        raise RuntimeError(f"{args}: expected exit {code}, got {proc.returncode}")
    return proc.stdout


def generate(path, count, seed):
    rng = np.random.default_rng(seed)
    rows = np.zeros((count, 3074), dtype=np.uint8)
    for i in range(count):
        label = i % 4
        rows[i, 0] = rows[i, 1] = label
        image = rng.integers(10, 60, (3, 32, 32), dtype=np.uint8)
        if label < 3:
            image[label, :, :] = rng.integers(180, 246, (32, 32), dtype=np.uint8)
        else:
            image[:, 8:24, 8:24] = 240
        rows[i, 2:] = image.ravel()
    rows.tofile(path)
    return rows[:, 1]


def cli(build, directory):
    app = build / "submission"
    train = directory / "train.bin"
    test = directory / "test.bin"
    cp = directory / "model.ckpt"
    pred = directory / "pred.txt"
    generate(train, 64, 2026)
    labels = generate(test, 41, 2027)
    run(app, "--help")
    run(app, code=2)
    run(app, "--mode", "bad", "--input", train, "--output", pred, code=2)
    run(app, "--input", test, "--output", pred, code=2)
    for name, data in (("empty", b""), ("short", b"x" * 3073), ("label", b"\xff" * 3074)):
        bad = directory / name
        bad.write_bytes(data)
        run(app, "--mode", "train", "--input", bad, "--output", cp, code=2)
    for name, data in (("empty", b""), ("invalid", bytes(569896))):
        cp.write_bytes(data)
        run(app, "--input", test, "--output", pred, code=2)
    cp.unlink()
    before = train.read_bytes()
    link = directory / "alias"
    os.link(train, link)
    run(app, "--mode", "train", "--input", train, "--output", link, code=1)
    assert train.read_bytes() == before
    link.unlink()
    link.symlink_to(train)
    run(app, "--mode", "train", "--input", train, "--output", link, code=1)
    link.unlink()
    run(app, "--mode", "train", "--input", train, "--output", cp)
    assert cp.is_file() and not cp.is_symlink() and cp.stat().st_nlink == 1
    assert 0 < cp.stat().st_size <= 128 * 1024 * 1024
    before = cp.read_bytes()
    run(app, "--input", test, "--output", pred)
    explicit = directory / "explicit.txt"
    run(app, "--mode", "eval", "--input", test, "--output", explicit)
    assert pred.read_bytes() == explicit.read_bytes()
    lines = pred.read_text().splitlines()
    assert all(line.isascii() and line.isdecimal() and 1 <= len(line) <= 2 for line in lines)
    predicted = np.array([int(x) for x in lines])
    assert len(predicted) == len(labels) and np.all((0 <= predicted) & (predicted < 100))
    accuracy = np.mean(predicted == labels)
    baseline = np.mean(labels == 0)
    print(f"synthetic top1={accuracy:.6f}, constant={baseline:.6f}")
    assert 1 - accuracy <= 0.2 * (1 - baseline) + 1e-12
    run(app, "--input", train, "--output", pred)
    train_pred = np.loadtxt(pred, dtype=int)
    train_labels = np.fromfile(train, dtype=np.uint8).reshape(-1, 3074)[:, 1]
    small_acc = np.mean(train_pred == train_labels)
    print(f"small-set top1={small_acc:.6f}")
    assert small_acc >= 0.95
    run(app, "--input", test, "--output", cp, code=1)
    link.symlink_to(cp)
    run(app, "--input", test, "--output", link, code=1)
    assert cp.read_bytes() == before
    print("[ok] CLI, checkpoint, synthetic learning and incomplete batches")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", type=Path, default=Path("build"))
    args = parser.parse_args()
    build = args.build.resolve()
    with tempfile.TemporaryDirectory() as root:
        p = Path(root)
        run(build / "ops_check", p / "ops.bin")
        run(build / "model_check", p / "model.bin")
        run(
            sys.executable, Path(__file__).with_name("reference.py"), p / "ops.bin", p / "model.bin"
        )
        cli(build, p)
    print("0 failures")


if __name__ == "__main__":
    main()
