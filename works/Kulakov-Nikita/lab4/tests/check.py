"""Correctness checks for the CUDA perceptron.

Run after building all targets:
    python3 tests/check.py --build build

Requires NumPy and PyTorch for the reference calculation.
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

LAB = Path(__file__).resolve().parents[1]
HIDDEN = 16
FAILURES = []


def report(name: str, ok: bool, detail: str) -> None:
    print(f"[{'ok' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAILURES.append(name)


def run(command, expected=0):
    process = subprocess.run([str(value) for value in command], capture_output=True, text=True)
    if process.returncode != expected:
        print(f"command failed: {command[0]}, returncode={process.returncode}", file=sys.stderr)
        print(process.stdout)
        print(process.stderr, file=sys.stderr)
    return process


def write_pairs(path: Path, x: np.ndarray, y: np.ndarray) -> None:
    np.savetxt(path, np.column_stack((x, y)), fmt="%.9g")


def read_dump(path: Path) -> dict[str, np.ndarray]:
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        name, *values = line.split()
        result[name] = np.asarray(values, dtype=np.float64)
    return result


def compare(name: str, actual, expected, tolerance: float) -> None:
    error = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
    report(name, error <= tolerance, f"max_abs_error={error:.3e}, tol={tolerance:.1e}")


def check_reduce(build: Path) -> None:
    process = run([build / "reduce_check"])
    report(
        "GPU reduce vs Thrust",
        process.returncode == 0,
        process.stdout.strip().splitlines()[-1] if process.stdout else process.stderr,
    )


def check_gradients(build: Path, work: Path) -> None:
    x = np.asarray([-2.1, -1.4, -0.3, 0.2, 0.8, 1.6, 2.4], dtype=np.float32)
    y = np.sin(1.3 * x).astype(np.float32)
    batch = work / "gradient_batch.txt"
    dump_path = work / "gradient_dump.txt"
    write_pairs(batch, x, y)
    learning_rate = 0.1
    step = 1.0e-2
    process = run([build / "gradcheck", batch, dump_path, 2026, learning_rate, step])
    if process.returncode != 0:
        report("gradient test executable", False, process.stderr.strip())
        return

    dump = read_dump(dump_path)
    params = torch.tensor(dump["params_before"], dtype=torch.float64, requires_grad=True)
    xt = torch.tensor(x, dtype=torch.float64).reshape(-1, 1)
    yt = torch.tensor(y, dtype=torch.float64).reshape(-1, 1)
    z = xt * params[:HIDDEN].reshape(1, HIDDEN) + params[HIDDEN : 2 * HIDDEN]
    hidden = torch.tanh(z)
    prediction = hidden @ params[2 * HIDDEN : 3 * HIDDEN].reshape(HIDDEN, 1)
    prediction = prediction + params[3 * HIDDEN :]
    loss = torch.mean((prediction - yt) ** 2)
    loss.backward()
    expected_after = params.detach() - learning_rate * params.grad

    compare(
        "forward hidden vs PyTorch",
        dump["hidden"],
        hidden.detach().numpy().ravel(),
        1e-6,
    )
    compare(
        "forward output vs PyTorch",
        dump["pred"],
        prediction.detach().numpy().ravel(),
        1e-6,
    )
    compare("MSE vs PyTorch", dump["loss"], [loss.item()], 1e-6)
    compare("analytic gradient vs PyTorch", dump["grad"], params.grad.numpy(), 1e-6)
    compare("SGD weights vs PyTorch", dump["params_after"], expected_after.numpy(), 1e-6)
    compare(
        "finite difference vs analytic gradient",
        dump["fd_grad"],
        dump["grad"],
        2e-4,
    )
    hidden_gradient = float(np.max(np.abs(dump["grad"][: 2 * HIDDEN])))
    report(
        "hidden layer gradient is nonzero",
        hidden_gradient > 1e-3,
        f"max_abs={hidden_gradient:.3e}",
    )


def check_training(build: Path, work: Path) -> None:
    data = LAB / "data"
    run_dir = work / "run"
    run_dir.mkdir()
    shutil.copy(data / "test.txt", run_dir / "test.txt")
    shutil.copy(data / "test_labels.txt", run_dir / "test_labels.txt")

    process = run(
        [
            build / "submission",
            "--mode",
            "train",
            "--input",
            data / "train.txt",
            "--val",
            data / "val.txt",
            "--output",
            run_dir / "model.ckpt",
        ]
    )
    if process.returncode == 0:
        print(process.stdout.strip())
    detail = process.stdout.splitlines()[-1] if process.stdout else process.stderr
    report("default training", process.returncode == 0, detail)
    if process.returncode != 0:
        return

    output_a = run_dir / "predictions_a.txt"
    output_b = run_dir / "predictions_b.txt"
    first = run([build / "submission", "--input", run_dir / "test.txt", "--output", output_a])
    second = run(
        [
            build / "submission",
            "--mode",
            "eval",
            "--input",
            run_dir / "test.txt",
            "--output",
            output_b,
        ]
    )
    eval_ok = first.returncode == 0 and second.returncode == 0
    same_output = eval_ok and output_a.read_bytes() == output_b.read_bytes()
    report("eval with and without --mode", same_output, "byte comparison")
    if not eval_ok:
        return

    prediction = np.loadtxt(output_a)
    labels = np.loadtxt(run_dir / "test_labels.txt")[:, 1]
    train_y = np.loadtxt(data / "train.txt")[:, 1]
    test_mse = float(np.mean((prediction - labels) ** 2))
    constant_mse = float(np.mean((labels - train_y.mean()) ** 2))
    dump_path = work / "gradient_dump.txt"
    untrained_mse = float("nan")
    if dump_path.exists():
        initial = read_dump(dump_path)["params_before"]
        w1 = initial[:HIDDEN]
        b1 = initial[HIDDEN : 2 * HIDDEN]
        w2 = initial[2 * HIDDEN : 3 * HIDDEN]
        b2 = initial[-1]
        test_x = np.loadtxt(run_dir / "test.txt")
        untrained = np.tanh(test_x[:, None] * w1[None, :] + b1) @ w2 + b2
        untrained_mse = float(np.mean((untrained - labels) ** 2))
    valid = prediction.shape == labels.shape and np.all(np.isfinite(prediction))
    report("finite prediction per test row", bool(valid), f"count={prediction.size}")
    report(
        "untrained network test MSE",
        np.isfinite(untrained_mse),
        f"{untrained_mse:.3e}",
    )
    report(
        "test MSE <= 20% of constant baseline",
        test_mse <= 0.2 * constant_mse,
        f"test={test_mse:.3e}, constant={constant_mse:.3e}",
    )


def check_partial_batch(build: Path, work: Path) -> None:
    x = np.linspace(-3.0, 3.0, 100, dtype=np.float32)
    y = np.sin(x)
    data = work / "partial_batch.txt"
    write_pairs(data, x, y)
    process = run(
        [
            build / "submission",
            "--mode",
            "train",
            "--input",
            data,
            "--output",
            work / "partial.ckpt",
            "--batch",
            32,
            "--epochs",
            1,
        ]
    )
    ok = process.returncode == 0 and "batches_per_epoch=4" in process.stdout
    report("last incomplete mini-batch", ok, "100 rows / batch 32 -> 4 batches")


def check_small_fit(build: Path, work: Path) -> None:
    x = np.asarray([-2.0, -0.7, 0.4, 2.1], dtype=np.float32)
    y = np.asarray([0.75, -0.4, 0.9, -0.8], dtype=np.float32)
    data = work / "small_fit.txt"
    write_pairs(data, x, y)
    process = run(
        [
            build / "submission",
            "--mode",
            "train",
            "--input",
            data,
            "--output",
            work / "small_fit.ckpt",
            "--batch",
            4,
            "--epochs",
            1500,
            "--lr",
            0.1,
        ]
    )
    if process.returncode != 0:
        report("small-set overfit", False, process.stderr.strip())
        return
    line = next((row for row in process.stdout.splitlines() if row.startswith("final")), "")
    mse = float(line.split("train_mse=")[1].split()[0]) if line else float("inf")
    report("small-set overfit", mse < 1e-4, f"final train_mse={mse:.3e}")


def check_cli(build: Path, work: Path) -> None:
    help_result = run([build / "submission", "--help"])
    report("--help", help_result.returncode == 0, "exit code 0")
    no_args = run([build / "submission"], expected=2)
    report("missing arguments", no_args.returncode == 2, "exit code 2")
    bad_mode = run(
        [build / "submission", "--mode", "unknown", "--input", "x", "--output", "y"],
        expected=2,
    )
    report("unknown mode", bad_mode.returncode == 2, "exit code 2")

    eval_dir = work / "bad_eval"
    eval_dir.mkdir()
    eval_input = eval_dir / "input.txt"
    eval_input.write_text("0.5\n", encoding="utf-8")
    missing = run(
        [build / "submission", "--input", eval_input, "--output", eval_dir / "out.txt"],
        expected=2,
    )
    report("missing checkpoint", missing.returncode == 2, "exit code 2")
    (eval_dir / "model.ckpt").write_text("", encoding="utf-8")
    empty = run(
        [build / "submission", "--input", eval_input, "--output", eval_dir / "out.txt"],
        expected=2,
    )
    report("empty checkpoint", empty.returncode == 2, "exit code 2")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=LAB / "build")
    args = parser.parse_args()
    build = args.build.resolve()
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        check_reduce(build)
        check_gradients(build, work)
        check_training(build, work)
        check_partial_batch(build, work)
        check_small_fit(build, work)
        check_cli(build, work)
    print(f"{len(FAILURES)} failures")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
