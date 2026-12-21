"""Run from the lab directory after building all three targets."""

import math
import subprocess
from pathlib import Path

import torch

build = Path("build").resolve()
data = build / "data"
data.mkdir(exist_ok=True)
torch.set_default_dtype(torch.float64)


def run(name, *args, stdin="", code=0):
    p = subprocess.run(
        [str(build / name), *map(str, args)], input=stdin, text=True, capture_output=True
    )
    if p.returncode != code:
        raise RuntimeError((name, args, p.returncode, p.stderr, p.stdout))
    return p.stdout


def reference(w, x):
    return torch.tanh(x[:, None] * w[:16] + w[16:32]) @ w[32:48] + w[48]


def step(n):
    x = torch.linspace(-2.9, 3.1, n)
    y = torch.sin(x) + 0.1
    inputs = f"{n}\n" + "".join(f"{a} {b}\n" for a, b in zip(x.tolist(), y.tolist()))

    def execute(trials):
        payload = inputs + f"{len(trials)}\n"
        for trial in trials:
            payload += " ".join(map(str, trial.tolist())) + "\n"
        return torch.tensor(list(map(float, run("step_check", stdin=payload).split())))

    weights = execute([])[:49]
    eps = 0.001
    indices = [0, 7, 18, 30, 33, 47, 48]
    trials = []
    for i in indices:
        for delta in [eps, -eps]:
            trial = weights.clone()
            trial[i] += delta
            trials.append(trial)
    start, loss, predictions, grad, after, losses = execute(trials).split(
        [49, 1, n, 49, 49, len(trials)]
    )
    assert torch.equal(weights, start)
    w = weights.requires_grad_()
    pred = reference(w, x)
    mse = torch.nn.functional.mse_loss(pred, y)
    mse.backward()
    assert w.grad[:16].abs().max() > 0.001
    torch.optim.SGD([w], lr=0.03).step()
    diff = (losses[::2] - losses[1::2]) / (2 * eps)
    for name, result, expected in [
        ("pred", predictions, pred),
        ("loss", loss, mse.reshape(1)),
        ("grad", grad, w.grad),
        ("sgd", after, w),
        ("finite", diff, grad[indices]),
    ]:
        error = (result - expected.detach()).abs().max().item()
        print(n, name, error)
        assert error < (0.0003 if name == "finite" else 0.000002)
    return start


def save(path, x, y=None):
    rows = (str(a) if y is None else f"{a} {y[i].item()}" for i, a in enumerate(x.tolist()))
    path.write_text("\n".join(rows) + "\n")


def fit(folder, x, y, *args):
    folder.mkdir(exist_ok=True)
    save(folder / "train.txt", x, y)
    print(
        run(
            "submission",
            "--mode",
            "train",
            "--input",
            folder / "train.txt",
            "--output",
            folder / "model.ckpt",
            *args,
        )
    )


def evaluate(folder, x, *args):
    save(folder / "x.txt", x)
    out = folder / "out.txt"
    run("submission", "--input", folder / "x.txt", "--output", out, *args)
    result = torch.tensor(list(map(float, out.read_text().split())))
    assert result.shape == x.shape and torch.isfinite(result).all()
    return result


def cli():
    assert "--input" in run("submission", "--help")
    run("submission", code=2)
    folder = data / "invalid"
    folder.mkdir(exist_ok=True)
    inputs = folder / "x.txt"
    inputs.write_text("0\n")
    args = ("--input", inputs, "--output", folder / "result.txt")
    missing = folder / "missing"
    missing.mkdir(exist_ok=True)
    (missing / "x.txt").write_text("0\n")
    run("submission", "--input", missing / "x.txt", "--output", folder / "result.txt", code=2)
    for content in ["", "0\n", "nan\n"]:
        (folder / "model.ckpt").write_text(content)
        run("submission", *args, code=2)
    run("submission", *args, "--mode", "bad", code=2)
    run("submission", *args, "--mode", "train", code=2)
    run("submission", *args, "--batch", "0", code=2)
    (folder / "model.ckpt").write_text("0\n" * 49)
    run("submission", "--input", inputs, "--output", folder, code=1)
    print("CLI OK")


def quality(initial):
    x = torch.linspace(-math.pi, math.pi, 1024)
    gap = x[1] - x[0]
    val = x[:-1] + gap / 3
    test = x[:-1] + gap * 2 / 3
    assert torch.cat([x, val, test]).float().unique().numel() == 3070
    fit(data, x, x.sin())
    assert (data / "model.ckpt").stat().st_size <= 1024**2
    for name, points in [("train", x), ("val", val), ("test", test)]:
        save(data / f"{name}_x.txt", points)
        pred = evaluate(data, points)
        target = points.sin()
        constant = ((x.sin().mean() - target) ** 2).mean().item()
        before = ((reference(initial, points) - target) ** 2).mean().item()
        mse = ((pred - target) ** 2).mean().item()
        print(name, "constant", constant, "initial", before, "trained", mse)
        assert mse < 0.2 * constant
    assert torch.equal(pred, evaluate(data, test, "--mode", "eval"))
    for i in [0, 256, 512, 768, 1022]:
        print("example", test[i].item(), target[i].item(), pred[i].item())
    multi = test.repeat(5)
    assert torch.allclose(evaluate(data, multi), pred.repeat(5), atol=1e-6, rtol=0)
    partial = data / "partial"
    fit(partial, x[:83], x[:83].sin(), "--epochs", "1")

    # Check an incomplete batch by comparing the optimized and baseline paths.
    checkpoint = (partial / "model.ckpt").read_bytes()
    fit(partial, x[:83], x[:83].sin(), "--epochs", "1", "--sync-loss")
    assert checkpoint == (partial / "model.ckpt").read_bytes()
    tiny = data / "tiny"
    x = torch.tensor([-2.0, -1.0, 1.0, 2.0])
    y = torch.tensor([-0.5, -0.8, 0.8, 0.5])
    fit(tiny, x, y, "--epochs", "6000")
    err = ((evaluate(tiny, x) - y) ** 2).mean().item()
    print("tiny", err)
    assert err < 1e-5


if __name__ == "__main__":
    print(run("loss_check"))
    cli()
    initial = step(19)
    step(300)
    quality(initial)
