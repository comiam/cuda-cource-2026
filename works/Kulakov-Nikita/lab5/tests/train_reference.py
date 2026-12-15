"""Train the matching PyTorch model from scratch for CIFAR-100 comparison."""

import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from reference import network


def read(path):
    records = np.fromfile(path, dtype=np.uint8).reshape(-1, 3074)
    return records[:, 2:], records[:, 1]


def split(labels, seed):
    mask = (1 << 64) - 1

    def key(index):
        z = (index + seed + 0x9E3779B97F4A7C15) & mask
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        return z ^ (z >> 31)

    train, val = [], []
    for label in range(100):
        group = np.flatnonzero(labels == label).tolist()
        group.sort(key=key)
        count = len(group) // 10
        val.extend(group[:count])
        train.extend(group[count:])
    return train, val


def run(model, pixels, labels, order, batch, optimizer=None):
    model.train(optimizer is not None)
    total = correct = 0
    with torch.set_grad_enabled(optimizer is not None):
        for start in range(0, len(order), batch):
            selected = order[start : start + batch]
            x = torch.from_numpy(pixels[selected].copy()).cuda().float()
            x = x.reshape(-1, 3, 32, 32) / 127.5 - 1
            y = torch.from_numpy(labels[selected].astype(np.int64)).cuda()
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total += loss.item() * len(selected)
            correct += (logits.argmax(1) == y).sum().item()
    return (total / len(order), correct / len(order)) if order else (float("nan"), float("nan"))


def learning_rate(peak, epoch, epochs, large):
    if not large:
        return peak * (1.0 if epoch < epochs * 2 // 3 else 0.2)
    warmup = min(3, epochs // 4)
    if epoch < warmup:
        return peak * (0.25 + 0.75 * (epoch + 1) / warmup)
    decay_intervals = epochs - warmup - 1
    if decay_intervals <= 0:
        return peak
    progress = (epoch - warmup) / decay_intervals
    return peak * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--lr", type=float)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    model = network().cuda()
    for layer in model.modules():
        if isinstance(layer, (torch.nn.Conv2d, torch.nn.Linear)):
            torch.nn.init.kaiming_normal_(layer.weight, mode="fan_in", nonlinearity="relu")
            torch.nn.init.zeros_(layer.bias)
    pixels, labels = read(args.train)
    large = len(labels) > 4096
    peak_lr = args.lr if args.lr is not None else (0.003 if large else 0.025)
    optimizer = torch.optim.SGD(model.parameters(), lr=peak_lr, momentum=0.9)
    train, val = split(labels, args.seed)
    rng = random.Random(args.seed)
    torch.cuda.synchronize()
    start = time.perf_counter()
    best = None
    best_weights = None
    for epoch in range(args.epochs):
        rng.shuffle(train)
        lr = learning_rate(peak_lr, epoch, args.epochs, large)
        optimizer.param_groups[0]["lr"] = lr
        tl, ta = run(model, pixels, labels, train, args.batch, optimizer)
        vl, va = run(model, pixels, labels, val, args.batch)
        if large and val and (best is None or (va, -vl) > (best[0], -best[1])):
            best = (va, vl, epoch + 1)
            best_weights = {
                name: tensor.detach().clone() for name, tensor in model.state_dict().items()
            }
        print(
            f"epoch={epoch + 1} lr={lr} train_loss={tl} train_accuracy={ta} val_loss={vl} val_accuracy={va}",
            flush=True,
        )
    torch.cuda.synchronize()
    print(f"training_ms={(time.perf_counter() - start) * 1000}")
    if best is not None:
        model.load_state_dict(best_weights)
        print(f"checkpoint_epoch={best[2]} val_loss={best[1]} val_accuracy={best[0]}")
    else:
        print(f"checkpoint_epoch={args.epochs}")
    pixels, labels = read(args.test)
    tl, ta = run(model, pixels, labels, list(range(len(labels))), args.batch)
    print(f"test_loss={tl} test_accuracy={ta}")


if __name__ == "__main__":
    main()
