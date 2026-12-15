"""Independent PyTorch reference for CUDA operation and network dumps."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Reader:
    def __init__(self, path):
        self.data = np.fromfile(path, dtype="<f4")
        self.offset = 0

    def take(self, *shape):
        count = int(np.prod(shape))
        result = self.data[self.offset : self.offset + count].copy()
        self.offset += count
        return torch.from_numpy(result.reshape(shape))

    def finish(self):
        assert self.offset == len(self.data)


def compare(name, actual, expected, atol=1e-5, rtol=1e-4):
    actual = actual.detach()
    expected = expected.detach()
    error = (actual - expected).abs().max().item()
    print(f"[ok] {name}: max_abs_error={error:.6e}, atol={atol}, rtol={rtol}")
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


def check_ops(path):
    r = Reader(path)
    x, gamma, beta = r.take(3, 7), r.take(7), r.take(7)
    dy, logits = r.take(3, 7), r.take(3, 100)
    for item in (x, gamma, beta, logits):
        item.requires_grad_()
    y = F.layer_norm(x, (7,), gamma, beta, 1e-5)
    (y * dy).sum().backward()
    for name, value in (
        ("LayerNorm", y),
        ("LayerNorm dx", x.grad),
        ("LayerNorm dgamma", gamma.grad),
        ("LayerNorm dbeta", beta.grad),
    ):
        compare(name, r.take(*value.shape), value)
    labels = torch.tensor([0, 5, 99])
    loss = F.cross_entropy(logits, labels, reduction="none")
    loss.mean().backward()
    compare("softmax", r.take(3, 100), logits.softmax(dim=1))
    compare("cross-entropy", r.take(3), loss, atol=1e-4)
    compare("cross-entropy gradient", r.take(3, 100), logits.grad)
    r.finish()


def network():
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 5, padding=2),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 48, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(48, 48, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(48, 32, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(512, 128),
        nn.LayerNorm(128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 100),
    )


def flat(model, gradient=False):
    return torch.cat([(p.grad if gradient else p).detach().reshape(-1) for p in model.parameters()])


def set_weights(model, values):
    offset = 0
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(values[offset : offset + p.numel()].reshape(p.shape))
            offset += p.numel()
    assert offset == values.numel()


def check_model(path):
    torch.set_num_threads(1)
    r = Reader(path)
    model = network()
    n_params = sum(p.numel() for p in model.parameters())
    x = r.take(2, 3, 32, 32)
    weights, gradient = r.take(n_params), r.take(n_params)
    set_weights(model, weights)
    current = x
    for i, layer in enumerate(model):
        current = layer(current)
        if i in (2, 5, 12, 16, 19):
            compare(f"network layer {i}", r.take(*current.shape), current, atol=3e-4)
    loss = F.cross_entropy(current, torch.tensor([1, 23]))
    compare("network loss", r.take(1), loss.reshape(1), atol=3e-4)
    loss.backward()
    compare("network all parameter gradients", gradient, flat(model, True), atol=5e-3)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.025, momentum=0.9)
    optimizer.step()
    compare("SGD update", r.take(n_params), flat(model), atol=2e-4)
    r.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ops", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    check_ops(args.ops)
    check_model(args.model)
