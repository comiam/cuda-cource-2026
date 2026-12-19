import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

LAB = Path(__file__).resolve().parents[1]
H = 16
SCALE = np.float32(1) / np.float32(np.pi)


def probe(binary, text, *args):
    output = subprocess.run([binary, *args], input=text, text=True, capture_output=True, check=True)
    return [np.fromstring(line, sep=" ") for line in output.stdout.splitlines()]


def check_gradients(binary):
    rng = np.random.default_rng(42)
    weights = rng.uniform(-0.4, 0.4, 49).astype(np.float32)
    points = rng.uniform(-1, 1, (37, 2)).astype(np.float32)
    lr = 0.08

    def run(w):
        text = f"{len(points)} {lr}\n" + " ".join(map(str, np.r_[w, points.ravel()]))
        return probe(binary, text)

    prediction, mse, gradients, updated = run(weights)
    w = torch.tensor(weights, requires_grad=True)
    xy = torch.tensor(points)
    hidden = torch.tanh(xy[:, :1] * SCALE * w[:H] + w[H : 2 * H])
    output = hidden @ w[2 * H : 3 * H] + w[-1]
    loss = torch.nn.functional.mse_loss(output, xy[:, 1])
    loss.backward()
    grad = w.grad.numpy()
    assert np.max(np.abs(grad[:H])) > 1e-4
    for actual, expected in (
        (prediction, output.detach().numpy()),
        (mse[0], loss.item()),
        (gradients, grad),
        (updated, weights - lr * grad),
    ):
        np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=3e-5)
    for i in (0, 7, 16, 31, 32, 48):
        step = 0.002
        delta = np.zeros_like(weights)
        delta[i] = step
        numeric = (run(weights + delta)[1][0] - run(weights - delta)[1][0]) / (2 * step)
        np.testing.assert_allclose(gradients[i], numeric, atol=1e-4, rtol=5e-3)
    print("Forward, MSE, gradients and SGD match PyTorch and finite differences")


def check_reduce(binary):
    rng = np.random.default_rng(2026)
    for n in (1, 127, 256, 511, 65539):
        values = rng.uniform(-1, 1, n).astype(np.float32)
        actual = probe(binary, f"{n}\n" + " ".join(map(str, values)), "reduce")[0][0]
        np.testing.assert_allclose(
            actual, values.sum(dtype=np.float64), atol=1e-6 * abs(values).sum()
        )
        print(f"Reduce n={n}: OK")


def invoke(binary, input_path, output_path, *args):
    return subprocess.run(
        [binary, "--input", input_path, "--output", output_path, *args], check=True
    )


def smoke(binary, graph_binary):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        x = np.linspace(-np.pi, np.pi, 37, dtype=np.float32)
        labels = 0.4 * x + 0.2
        np.savetxt(root / "train.txt", np.column_stack((x, labels)), fmt="%.9g")
        np.savetxt(root / "eval.txt", x, fmt="%.9g")
        invoke(binary, root / "train.txt", root / "model.ckpt", "--mode", "train", "--batch", "16")
        invoke(binary, root / "eval.txt", root / "default.txt")
        invoke(binary, root / "eval.txt", root / "explicit.txt", "--mode", "eval")
        predictions = np.loadtxt(root / "default.txt")
        np.testing.assert_array_equal(predictions, np.loadtxt(root / "explicit.txt"))
        mse = np.mean((predictions - labels) ** 2)
        assert mse <= 0.2 * labels.var(), mse
        print(f"Small dataset, supplied labels: MSE={mse:.6g}")
        if graph_binary:
            # Две фазы SGD и последний батч из пяти точек.
            run = subprocess.run(
                [
                    graph_binary,
                    "--mode",
                    "train",
                    "--batch",
                    "16",
                    "--input",
                    root / "train.txt",
                    "--output",
                    root / "model.ckpt",
                ],
                check=True,
                text=True,
                stdout=subprocess.PIPE,
            )
            assert "graph_launches=799" in run.stdout.splitlines(), run.stdout
            invoke(graph_binary, root / "eval.txt", root / "graph.txt")
            np.testing.assert_allclose(
                np.loadtxt(root / "graph.txt"), predictions, rtol=3e-5, atol=3e-6
            )
            print("CUDA Graphs: 799 epoch launches, predictions match the direct run")


def make_data(root):
    root.mkdir(parents=True, exist_ok=True)
    x = np.linspace(-np.pi, np.pi, 1301, dtype=np.float32)
    np.random.default_rng(42).shuffle(x)
    for name, points in zip(("train", "val", "test"), (x[:1001], x[1001:1151], x[1151:])):
        np.savetxt(root / f"{name}-xy.txt", np.column_stack((points, np.sin(points))), fmt="%.9g")
        np.savetxt(root / f"{name}.txt", points, fmt="%.9g")


def metrics(binary, verifier, root):
    constant = np.loadtxt(root / "train-xy.txt")[:, 1].mean()
    initial = probe(verifier, "", "initial")[0].astype("<f4")
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        (work / "model.ckpt").write_bytes(b"CUDAMLP1" + initial.tobytes())
        for split in ("train", "val", "test"):
            xy = np.loadtxt(root / f"{split}-xy.txt")
            np.savetxt(work / "x.txt", xy[:, 0], fmt="%.9g")
            invoke(binary, root / f"{split}.txt", work / "trained.txt")
            invoke(binary, work / "x.txt", work / "initial.txt")
            trained = np.loadtxt(work / "trained.txt")
            baseline = np.loadtxt(work / "initial.txt")
            losses = [np.mean((p - xy[:, 1]) ** 2) for p in (trained, baseline, constant)]
            print(
                f"{split}: trained={losses[0]:.6g} initial={losses[1]:.6g} constant={losses[2]:.6g}"
            )
            for point, predicted in zip(xy[:3], trained[:3]):
                print(f"  x={point[0]:.5f} target={point[1]:.5f} prediction={predicted:.5f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=LAB / "build/submission")
    parser.add_argument("--probe", type=Path, default=LAB / "build/probe")
    parser.add_argument("--graph-binary", type=Path, help="compare with a LAB4_GRAPHS=ON build")
    parser.add_argument("--make-data", type=Path)
    parser.add_argument("--metrics", type=Path)
    args = parser.parse_args()
    if args.make_data:
        make_data(args.make_data)
    elif args.metrics:
        metrics(args.binary.resolve(), args.probe.resolve(), args.metrics)
    else:
        check_gradients(args.probe.resolve())
        check_reduce(args.probe.resolve())
        smoke(args.binary.resolve(), args.graph_binary)


if __name__ == "__main__":
    main()
