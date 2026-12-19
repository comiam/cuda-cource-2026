import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from reference import AlexNetSmall
from torch.nn import functional as F

LAB = Path(__file__).resolve().parents[1]


def probe(binary, mode, n, *arrays, paths=()):
    text = f"{n}\n" + "\n".join(" ".join(map(str, np.asarray(a).ravel())) for a in arrays)
    result = subprocess.run(
        [binary, mode, *paths], input=text, capture_output=True, text=True, check=True
    )
    return [np.fromstring(line, sep=" ") for line in result.stdout.splitlines()]


def check_scan(binary, rng):
    for mask in (
        np.array([], dtype=int),
        np.zeros(257, dtype=int),
        np.ones(511, dtype=int),
        rng.integers(0, 2, 70_019),
    ):
        count, indices = probe(binary, "scan", len(mask), mask)
        expected = np.flatnonzero(mask)
        np.testing.assert_equal(count[0], len(expected))
        np.testing.assert_array_equal(indices, expected)
        print(f"Scan: n={len(mask)}, count={len(expected)}")


def check_norm(binary, rng):
    x, dy = rng.normal(size=(2, 3, 128)).astype(np.float32)
    gamma, beta = rng.normal(size=(2, 128)).astype(np.float32)
    inputs = [torch.tensor(values, requires_grad=True) for values in (x, gamma, beta)]
    y = F.layer_norm(inputs[0], (128,), inputs[1], inputs[2], 1e-5)
    y.backward(torch.tensor(dy))
    actual = probe(binary, "norm", len(x), x, gamma, beta, dy)
    expected = [y.detach().numpy(), *(v.grad.numpy() for v in inputs)]
    for got, want in zip(actual, expected):
        np.testing.assert_allclose(got, want.ravel(), atol=8e-6, rtol=5e-5)

    arrays = [x, gamma, beta]
    for which, index in ((0, 7), (1, 23), (2, 5)):
        step = 0.01
        change = np.zeros_like(arrays[which])
        change.flat[index] = step
        left, right = arrays.copy(), arrays.copy()
        left[which] = arrays[which] - change
        right[which] = arrays[which] + change
        delta = (
            probe(binary, "norm", len(x), *right, dy)[0]
            - probe(binary, "norm", len(x), *left, dy)[0]
        )
        np.testing.assert_allclose(
            actual[which + 1][index], delta @ dy.ravel() / (2 * step), atol=1e-3
        )
    print("LayerNorm: forward and all gradients match PyTorch and finite differences")


def check_loss(binary, rng):
    logits = rng.normal(100, 25, size=(3, 100)).astype(np.float32)
    labels = rng.integers(0, 100, 3)
    x = torch.tensor(logits, requires_grad=True)
    loss = F.cross_entropy(x, torch.tensor(labels), reduction="none")
    loss.mean().backward()
    actual, predictions, gradient = probe(binary, "loss", len(labels), logits, labels)
    np.testing.assert_allclose(actual, loss.detach().numpy(), atol=2e-5, rtol=3e-5)
    np.testing.assert_array_equal(predictions, logits.argmax(axis=1))
    np.testing.assert_allclose(gradient, x.grad.numpy().ravel(), atol=3e-6, rtol=3e-5)
    for index in (labels[0], logits.argmax(axis=1)[0], 100 + labels[1]):
        delta = np.zeros_like(logits)
        delta.flat[index] = 0.02
        left = probe(binary, "loss", len(labels), logits - delta, labels)[0].mean()
        right = probe(binary, "loss", len(labels), logits + delta, labels)[0].mean()
        np.testing.assert_allclose(gradient[index], (right - left) / 0.04, atol=6e-4)
    print("Cross-entropy: stable loss, predictions and backward match PyTorch")


def check_model(binary, work, rng):
    model = AlexNetSmall()
    flat = probe(binary, "initial", 0)[0].astype(np.float32)
    model.load_flat(flat)
    records = rng.integers(0, 256, (2, 3074), dtype=np.uint8)
    records[:, :2] = [[0, 10], [1, 35]]
    path = work / "step.bin"
    records.tofile(path)
    n = len(records)
    values, normalized, gradients, loss = probe(binary, "model", n, flat, paths=(path,))
    x = torch.tensor(records[:, 2:].reshape(n, 3, 32, 32)).float() * (2.0 / 255.0) - 1
    saved = []
    hook = model.norm.register_forward_hook(lambda _layer, _input, y: saved.append(y.detach()))
    expected = model(x)
    hook.remove()
    score = F.cross_entropy(expected, torch.tensor(records[:, 1], dtype=torch.long))
    score.backward()
    grad = np.concatenate([p.grad.numpy().ravel() for p in model.ordered_parameters()])
    np.testing.assert_allclose(values, expected.detach().numpy().ravel(), atol=3e-4, rtol=2e-3)
    np.testing.assert_allclose(normalized, F.relu(saved[0]).numpy().ravel(), atol=3e-4, rtol=2e-3)
    np.testing.assert_allclose(gradients, grad, atol=3e-4, rtol=3e-3)
    np.testing.assert_allclose(loss[0], score.item(), atol=2e-4)
    for index in (0, len(flat) - 257, len(flat) - 1):
        delta = np.zeros_like(flat)
        delta[index] = 0.01
        minus = probe(binary, "model", n, flat - delta, paths=(path,))[3][0]
        plus = probe(binary, "model", n, flat + delta, paths=(path,))[3][0]
        np.testing.assert_allclose(gradients[index], (plus - minus) / 0.02, atol=6e-3)
    print("CNN step: hidden activations, logits, loss and gradients match PyTorch")


def synthetic(rng, count):
    labels = np.tile(np.array([2, 17, 61, 93]), (count + 3) // 4)[:count]
    rng.shuffle(labels)
    data = rng.integers(4, 36, (count, 3074), dtype=np.uint8)
    data[:, 0] = 0
    data[:, 1] = labels
    for i, label in enumerate(labels):
        plane = data[i, 2:].reshape(3, 32, 32)
        y, x = rng.integers(2, 8, 2)
        channel = (2, 17, 61, 93).index(label)
        if channel < 3:
            plane[channel, y : y + 20, x : x + 20] += 160
        else:
            plane[:, y : y + 20, x : x + 20] += 160
    return data


def invoke(binary, src, dst, *args, check=True):
    return subprocess.run([binary, "--input", src, "--output", dst, *args], check=check)


def smoke(binary, work, rng):
    train, test = synthetic(rng, 101), synthetic(rng, 27)
    train.tofile(work / "train.bin")
    test.tofile(work / "test.bin")
    weights = work / "model.ckpt"
    invoke(binary, work / "train.bin", weights, "--mode", "train")
    assert 0 < weights.stat().st_size <= 128 * 1024**2
    original = weights.read_bytes()
    output = work / "pred.txt"
    indices = work / "errors.txt"
    invoke(binary, work / "test.bin", output, "--errors", indices)
    prediction = np.loadtxt(output, dtype=int, ndmin=1)
    np.testing.assert_equal(prediction.shape, (len(test),))
    expected = np.flatnonzero(prediction != test[:, 1])
    np.testing.assert_array_equal(
        [int(line) for line in indices.read_text().splitlines()], expected
    )
    invoke(binary, work / "test.bin", work / "explicit.txt", "--mode", "eval")
    assert (
        output.read_bytes() == (work / "explicit.txt").read_bytes()
        and weights.read_bytes() == original
    )
    for name in ("hard.bin", "sym.bin"):
        alias = work / name
        if name.startswith("hard"):
            os.link(work / "test.bin", alias)
        else:
            alias.symlink_to(work / "test.bin")
        assert invoke(binary, work / "test.bin", alias, check=False).returncode == 1
    np.testing.assert_array_equal(np.fromfile(work / "test.bin", np.uint8), test.ravel())
    invalid = work / "bad.bin"
    wrong_label = test.copy()
    wrong_label[0, 1] = 100
    for data in (b"", test.tobytes()[:-1], wrong_label.tobytes()):
        invalid.write_bytes(data)
        assert invoke(binary, invalid, output, check=False).returncode == 2
        assert invoke(binary, invalid, output, "--mode", "train", check=False).returncode == 2
    damaged = bytearray(original)
    damaged[12] ^= 1
    weights.write_bytes(damaged)
    assert invoke(binary, work / "test.bin", output, check=False).returncode == 2
    weights.write_bytes(original)
    constant = np.bincount(train[:, 1]).argmax()
    base = np.count_nonzero(test[:, 1] != constant)
    assert len(expected) <= 0.2 * base, (len(expected), base)
    print(f"Synthetic holdout: {len(expected)} errors, constant baseline {base}")


def check_graphs(binary, graph_binary, work, rng):
    # Два полных батча и один неполный. За шесть эпох сменятся все три lr.
    src = work / "graph-input.bin"
    synthetic(rng, 37).tofile(src)
    weights = work / "model.ckpt"
    args = [
        "--mode",
        "train",
        "--batch",
        "16",
        "--epochs",
        "6",
        "--input",
        src,
        "--output",
        weights,
    ]
    subprocess.run([binary, *args], check=True)
    direct = weights.read_bytes()
    run = subprocess.run([graph_binary, *args], check=True, text=True, stdout=subprocess.PIPE)
    assert "graph_launches=15" in run.stdout.splitlines(), run.stdout
    # Пропускаем заголовок (8 байт) и контрольную сумму (4 байта).
    np.testing.assert_allclose(
        np.frombuffer(weights.read_bytes()[8:-4], dtype="<f4"),
        np.frombuffer(direct[8:-4], dtype="<f4"),
        rtol=3e-4,
        atol=3e-5,
    )
    print("CUDA Graphs: 15 batch launches, Adam weights match the direct run")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=LAB / "build/submission")
    parser.add_argument("--probe", type=Path, default=LAB / "build/probe")
    parser.add_argument("--graph-binary", type=Path, help="compare with a LAB5_GRAPHS=ON build")
    parser.add_argument("--train", action="store_true", help="also train on a synthetic smoke test")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    verifier = args.probe.resolve()
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        check_scan(verifier, rng)
        check_norm(verifier, rng)
        check_loss(verifier, rng)
        check_model(verifier, work, rng)
        if args.train:
            smoke(args.binary.resolve(), work, rng)
        if args.graph_binary:
            check_graphs(args.binary.resolve(), args.graph_binary.resolve(), work, rng)


if __name__ == "__main__":
    main()
