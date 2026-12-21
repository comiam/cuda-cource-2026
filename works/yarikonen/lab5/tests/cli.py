import subprocess
import tempfile
from pathlib import Path

import numpy as np

exe = Path("build/submission").resolve()


def run(*args, code=0):
    p = subprocess.run([exe, *map(str, args)], capture_output=True, text=True)
    assert p.returncode == code, (p.returncode, args, p.stdout, p.stderr)
    return p.stdout


def generate(folder):
    rng = np.random.default_rng(42)
    colors = np.array([[200, 0, 0], [0, 200, 0], [0, 0, 200], [175, 180, 185]])
    for n, name in [(131, "train"), (53, "test")]:
        y = np.arange(n) % 4
        rng.shuffle(y)
        rgb = colors[y, :, None] + rng.integers(0, 40, (n, 3, 1024))
        np.column_stack((y, 10 + y, rgb.reshape(n, -1))).astype("uint8").tofile(folder / name)
    return y + 10


def check(folder):
    train = folder / "train"
    test = folder / "test"
    pred = folder / "out"
    model = folder / "model.ckpt"
    y = generate(folder)
    history = folder / "history"
    run(
        "--mode",
        "train",
        "--input",
        train,
        "--output",
        folder / "fixed.ckpt",
        "--epochs",
        2,
        "--history",
        history,
        "--no-shuffle",
    )
    indices = np.fromfile(history / "order.bin", np.int32)
    np.testing.assert_array_equal(indices, np.tile(np.arange(131), 2))
    args = ["--input", test, "--output", pred]
    run(*args, code=2)
    for bad in [b"", b"bad"]:
        model.write_bytes(bad)
        run(*args, code=2)
    run("--input", test, "--output", test, code=1)
    run("--input", test, "--output", model, code=1)
    other = folder / "alias"
    other.hardlink_to(test)
    run("--mode", "train", "--input", test, "--output", other, code=1)
    other.unlink()
    for bad in [b"", bytes(3073), bytes([20]) + bytes(3073), bytes([0, 100]) + bytes(3072)]:
        path = folder / "bad"
        path.write_bytes(bad)
        for mode in ["train", "eval"]:
            run("--mode", mode, "--input", path, "--output", pred, code=2)
    run("--mode", "train", "--input", train, "--output", model)
    ckpt = model.read_bytes()
    print(run(*args))
    first = pred.read_bytes()
    labels = np.loadtxt(pred, dtype=int)
    assert labels.shape == y.shape and np.mean(labels != y) <= 0.15
    raw = np.fromfile(test, dtype=np.uint8).reshape(-1, 3074)
    raw[:, 1] = 99
    raw.tofile(test)
    run("--mode", "eval", *args)
    assert pred.read_bytes() == first and model.read_bytes() == ckpt
    model.write_bytes(ckpt[:-1] + bytes([ckpt[-1] ^ 1]))
    run(*args, code=2)


if __name__ == "__main__":
    assert "--input" in run("--help")
    run(code=2)
    with tempfile.TemporaryDirectory() as folder:
        check(Path(folder))
    print("CLI OK")
