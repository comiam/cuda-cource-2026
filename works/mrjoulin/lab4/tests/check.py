"""End-to-end checks of Lab 4 against PyTorch and NumPy references.

Run from the lab directory after building all targets:
    python3 tests/check.py [--build build]

Needs NumPy and PyTorch. Every check prints one line; the exit code is 1 if any check fails.
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

LAB = Path(__file__).resolve().parent.parent
HIDDEN = 16
SEED = 2026
FAILURES = []


def report(name: str, ok: bool, details: str) -> None:
    print(f"[{'ok' if ok else 'FAIL'}] {name}: {details}")
    if not ok:
        FAILURES.append(name)


def run(args, expect: int = 0):
    proc = subprocess.run([str(a) for a in args], capture_output=True, text=True)
    if proc.returncode != expect:
        print(proc.stdout, proc.stderr, sep="\n")
    return proc


def write_points(path: Path, x: np.ndarray, y=None) -> None:
    cols = [x] if y is None else [x, y]
    np.savetxt(path, np.column_stack(cols), fmt="%.9g")


def read_dump(path: Path) -> dict:
    out = {}
    for line in path.read_text().splitlines():
        name, *values = line.split()
        out[name] = np.array(values, dtype=np.float64)
    return out


def read_checkpoint(path: Path):
    lines = path.read_text().split()
    x_mean, x_scale = float(lines[3]), float(lines[5])
    params = np.array(lines[8:], dtype=np.float64)
    return x_mean, x_scale, params


def torch_net(params: np.ndarray) -> torch.nn.Sequential:
    """1 -> 16 (tanh) -> 1 in float64 with parameters in the w1 | b1 | w2 | b2 layout."""
    net = torch.nn.Sequential(
        torch.nn.Linear(1, HIDDEN), torch.nn.Tanh(), torch.nn.Linear(HIDDEN, 1)
    ).double()
    p = torch.tensor(params, dtype=torch.float64)
    with torch.no_grad():
        net[0].weight.copy_(p[0:HIDDEN].reshape(HIDDEN, 1))
        net[0].bias.copy_(p[HIDDEN : 2 * HIDDEN])
        net[2].weight.copy_(p[2 * HIDDEN : 3 * HIDDEN].reshape(1, HIDDEN))
        net[2].bias.copy_(p[3 * HIDDEN :])
    return net


def flat_grads(net: torch.nn.Sequential) -> np.ndarray:
    parts = [net[0].weight.grad, net[0].bias.grad, net[2].weight.grad, net[2].bias.grad]
    return torch.cat([g.reshape(-1) for g in parts]).numpy()


def flat_params(net: torch.nn.Sequential) -> np.ndarray:
    return torch.cat([p.detach().reshape(-1) for p in net.parameters()]).numpy()


def predict(params: np.ndarray, x: np.ndarray, x_mean: float, x_scale: float) -> np.ndarray:
    net = torch_net(params)
    with torch.no_grad():
        xt = torch.tensor((x - x_mean) / x_scale, dtype=torch.float64).reshape(-1, 1)
        return net(xt).reshape(-1).numpy()


# ---------------------------------------------------------------------------
# Reduce
# ---------------------------------------------------------------------------


def check_reduce(build: Path) -> None:
    proc = run([build / "reduce_check"])
    last = proc.stdout.strip().splitlines()[-1] if proc.stdout else proc.stderr
    report("reduce vs thrust::reduce", proc.returncode == 0, last)


# ---------------------------------------------------------------------------
# One SGD step against PyTorch, finite differences
# ---------------------------------------------------------------------------


def check_step(build: Path, tmp: Path, n: int, lr: float, fd_step: float) -> None:
    rng = np.random.default_rng(SEED + n)
    x = rng.uniform(-1.7, 1.7, n).astype(np.float32)
    y = np.sin(x * 1.8).astype(np.float32)
    batch = tmp / f"batch_{n}.txt"
    dump_path = tmp / f"dump_{n}.txt"
    write_points(batch, x, y)
    proc = run([build / "gradcheck", batch, dump_path, SEED, lr, fd_step])
    if proc.returncode != 0:
        report(f"gradcheck n={n}", False, proc.stderr.strip())
        return
    dump = read_dump(dump_path)

    net = torch_net(dump["params_before"])
    xt = torch.tensor(x, dtype=torch.float64).reshape(-1, 1)
    yt = torch.tensor(y, dtype=torch.float64).reshape(-1, 1)
    hidden = torch.tanh(net[0](xt))
    pred = net(xt)
    loss = torch.nn.functional.mse_loss(pred, yt)
    loss.backward()
    grads = flat_grads(net)
    torch.optim.SGD(net.parameters(), lr=lr).step()

    def compare(name, ours, ref, atol):
        err = float(np.max(np.abs(ours - ref)))
        report(f"step n={n} {name}", err <= atol, f"max_abs_err={err:.2e} (tol {atol:.0e})")

    compare("hidden", dump["hidden"], hidden.detach().numpy().reshape(-1), 1e-6)
    compare("forward", dump["pred"], pred.detach().numpy().reshape(-1), 1e-6)
    compare("loss", dump["loss"], np.array([loss.item()]), 1e-6)
    compare("grad", dump["grad"], grads, 1e-6)
    compare("params after SGD", dump["params_after"], flat_params(net), 1e-6)
    hidden_grad = float(np.max(np.abs(grads[: 2 * HIDDEN])))
    report(
        f"step n={n} hidden layer grad nonzero", hidden_grad > 1e-3, f"max |g|={hidden_grad:.3f}"
    )

    # Central differences of the float32 GPU loss: rounding error ~ eps * L / h.
    fd_err = np.abs(dump["fd_grad"] - dump["grad"])
    worst = int(np.argmax(fd_err))
    report(
        f"finite differences n={n} h={fd_step:g}",
        fd_err[worst] <= 2e-4,
        f"max_abs_err={fd_err[worst]:.2e} at param {worst} "
        f"(analytic {dump['grad'][worst]:.5f}, numeric {dump['fd_grad'][worst]:.5f}, tol 2e-4)",
    )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train(build: Path, train_file: Path, ckpt: Path, *extra) -> subprocess.CompletedProcess:
    return run(
        [build / "submission", "--mode", "train", "--input", train_file, "--output", ckpt, *extra]
    )


def final_train_mse(proc: subprocess.CompletedProcess) -> float:
    line = next(s for s in proc.stdout.splitlines() if s.startswith("final"))
    return float(line.split("train_mse=")[1].split()[0])


def check_sin(build: Path, tmp: Path) -> None:
    """Default training as the grader runs it, then eval on held-out grid points."""
    data = LAB / "data"
    work = tmp / "sin"
    work.mkdir()
    shutil.copy(data / "test.txt", work / "test.txt")
    proc = train(build, data / "train.txt", work / "model.ckpt")
    if proc.returncode != 0:
        report("train default", False, proc.stderr.strip())
        return
    for args in ([], ["--mode", "eval"]):
        out = work / f"pred{len(args)}.txt"
        proc = run([build / "submission", *args, "--input", work / "test.txt", "--output", out])
        report(f"eval {' '.join(args) or '(no --mode)'}", proc.returncode == 0, proc.stdout.strip())
    same = (work / "pred0.txt").read_bytes() == (work / "pred2.txt").read_bytes()
    report("eval with and without --mode identical", same, "byte compare")

    labels = np.loadtxt(data / "test_labels.txt")
    train_y = np.loadtxt(data / "train.txt")[:, 1]
    pred = np.loadtxt(work / "pred0.txt")
    ok_shape = pred.shape == labels[:, 0].shape and bool(np.all(np.isfinite(pred)))
    report("predictions: one finite value per input line", ok_shape, f"{pred.size} values")
    test_mse = float(np.mean((pred - labels[:, 1]) ** 2))
    const_mse = float(np.mean((train_y.mean() - labels[:, 1]) ** 2))
    x_mean, x_scale, _ = read_checkpoint(work / "model.ckpt")
    init = read_dump(tmp / "dump_7.txt")["params_before"]  # seed 2026 = untrained net
    untrained_mse = float(
        np.mean((predict(init, labels[:, 0], x_mean, x_scale) - labels[:, 1]) ** 2)
    )
    report(
        "test MSE <= 0.2 * constant MSE",
        test_mse <= 0.2 * const_mse,
        f"test={test_mse:.3e} constant={const_mse:.4f} untrained={untrained_mse:.4f}",
    )
    for x in (-3.0, -1.5708, 0.0, 1.0, 2.5):
        i = int(np.argmin(np.abs(labels[:, 0] - x)))
        print(f"    x={labels[i, 0]:+.4f} sin={labels[i, 1]:+.5f} pred={pred[i]:+.5f}")


def check_overfit(build: Path, tmp: Path) -> None:
    """8 points with arbitrary labels: 16 hidden units can fit them exactly."""
    rng = np.random.default_rng(SEED)
    x = np.linspace(-3, 3, 8)
    y = rng.uniform(-1, 1, 8)
    path = tmp / "overfit.txt"
    write_points(path, x, y)
    proc = train(
        build, path, tmp / "overfit.ckpt", "--batch", "8", "--steps", "20000", "--lr", "0.2"
    )
    mse = final_train_mse(proc) if proc.returncode == 0 else float("nan")
    report("overfit 8 random labels", mse < 1e-5, f"final train_mse={mse:.2e}")


def check_partial_batch_and_loops(build: Path, tmp: Path) -> None:
    """100 points, batch 32: three full batches and one of 4 rows. All loops agree."""
    rng = np.random.default_rng(SEED + 1)
    x = rng.uniform(-np.pi, np.pi, 100)
    path = tmp / "partial.txt"
    write_points(path, x, np.sin(x))
    ckpts = {}
    for loop in ("copy", "resident", "graph"):
        ckpts[loop] = tmp / f"partial_{loop}.ckpt"
        proc = train(build, path, ckpts[loop], "--steps", "4000", "--loop", loop)
        ok = proc.returncode == 0 and "batches_per_epoch=4" in proc.stdout
        report(f"partial batch, loop {loop}", ok, proc.stdout.splitlines()[-2] if ok else "")
    base = ckpts["copy"].read_bytes()
    same = all(ckpts[k].read_bytes() == base for k in ckpts)
    report("copy, resident and graph give identical weights", same, "byte compare of checkpoints")


# ---------------------------------------------------------------------------
# CLI errors
# ---------------------------------------------------------------------------


def check_errors(build: Path, tmp: Path) -> None:
    exe = build / "submission"
    good = LAB / "data" / "train.txt"
    nockpt = tmp / "nockpt"
    nockpt.mkdir()
    (nockpt / "in.txt").write_text("0.5\n")
    empty_ckpt = tmp / "empty"
    empty_ckpt.mkdir()
    (empty_ckpt / "in.txt").write_text("0.5\n")
    (empty_ckpt / "model.ckpt").write_text("")
    bad_ckpt = tmp / "bad"
    bad_ckpt.mkdir()
    (bad_ckpt / "in.txt").write_text("0.5\n")
    (bad_ckpt / "model.ckpt").write_text("lab4-mlp 16\nx_mean 0\nx_scale 1\nparams 49\n1 2 3\n")
    (tmp / "empty.txt").write_text("\n\n")
    (tmp / "one_col.txt").write_text("1.0 0.5\n2.0\n")
    (tmp / "nan.txt").write_text("1.0 nan\n")
    (tmp / "word.txt").write_text("1.0 abc\n")
    cases = [
        ("--help", [exe, "--help"], 0),
        ("no arguments", [exe], 2),
        ("unknown flag", [exe, "--input", good, "--output", tmp / "o", "--foo", "1"], 2),
        ("unknown mode", [exe, "--mode", "test", "--input", good, "--output", tmp / "o"], 2),
        ("missing value", [exe, "--input"], 2),
        (
            "bad batch",
            [exe, "--mode", "train", "--input", good, "--output", tmp / "o", "--batch", "0"],
            2,
        ),
        (
            "bad lr",
            [exe, "--mode", "train", "--input", good, "--output", tmp / "o", "--lr", "-1"],
            2,
        ),
        (
            "bad loop",
            [exe, "--mode", "train", "--input", good, "--output", tmp / "o", "--loop", "x"],
            2,
        ),
        (
            "train missing input",
            [exe, "--mode", "train", "--input", tmp / "nope.txt", "--output", tmp / "o"],
            2,
        ),
        (
            "train empty input",
            [exe, "--mode", "train", "--input", tmp / "empty.txt", "--output", tmp / "o"],
            2,
        ),
        (
            "train one column",
            [exe, "--mode", "train", "--input", tmp / "one_col.txt", "--output", tmp / "o"],
            2,
        ),
        (
            "train nan label",
            [exe, "--mode", "train", "--input", tmp / "nan.txt", "--output", tmp / "o"],
            2,
        ),
        (
            "train not a number",
            [exe, "--mode", "train", "--input", tmp / "word.txt", "--output", tmp / "o"],
            2,
        ),
        ("eval missing checkpoint", [exe, "--input", nockpt / "in.txt", "--output", tmp / "o"], 2),
        (
            "eval empty checkpoint",
            [exe, "--input", empty_ckpt / "in.txt", "--output", tmp / "o"],
            2,
        ),
        ("eval broken checkpoint", [exe, "--input", bad_ckpt / "in.txt", "--output", tmp / "o"], 2),
        (
            "train unwritable output",
            [
                exe,
                "--mode",
                "train",
                "--input",
                tmp / "overfit.txt",
                "--output",
                tmp / "no_dir" / "m.ckpt",
                "--steps",
                "10",
            ],
            1,
        ),
    ]
    for name, args, expect in cases:
        proc = run(args, expect)
        detail = (proc.stderr.strip().splitlines() or [""])[0]
        report(
            f"exit code: {name}",
            proc.returncode == expect,
            f"{proc.returncode} (want {expect}) {detail}",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=LAB / "build")
    args = parser.parse_args()
    build = args.build.resolve()
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        check_reduce(build)
        check_step(build, tmp, n=7, lr=0.1, fd_step=1e-2)
        check_step(build, tmp, n=300, lr=0.1, fd_step=1e-2)
        check_sin(build, tmp)
        check_overfit(build, tmp)
        check_partial_batch_and_loops(build, tmp)
        check_errors(build, tmp)
    print(f"{len(FAILURES)} failures")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
