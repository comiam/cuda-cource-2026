import argparse
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class AlexNetSmall(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.Conv2d(a, b, 3, padding=1)
                for a, b in zip((3, 16, 24, 32, 32), (16, 24, 32, 32, 32))
            ]
            + [nn.Linear(512, 128), nn.Linear(128, 96), nn.Linear(96, 100)]
        )
        self.norm = nn.LayerNorm(128, eps=1e-5)

    def ordered_parameters(self):
        return [p for layer in [*self.layers, self.norm] for p in (layer.weight, layer.bias)]

    def load_flat(self, flat):
        offset = 0
        with torch.no_grad():
            for param in self.ordered_parameters():
                end = offset + param.numel()
                param.copy_(torch.from_numpy(flat[offset:end]).reshape(param.shape))
                offset = end
        assert offset == flat.size

    def forward(self, x):
        for i, layer in enumerate(self.layers[:5]):
            x = F.relu(layer(x))
            if i in (0, 1, 4):
                x = F.max_pool2d(x, 2)
        x = F.relu(self.norm(self.layers[5](x.flatten(1))))
        return self.layers[7](F.relu(self.layers[6](x)))


def batches(records, order, batch, device):
    for start in range(0, len(order), batch):
        data = records[order[start : start + batch]]
        x = torch.from_numpy(data[:, 2:].reshape(-1, 3, 32, 32)).to(device).float()
        target = torch.tensor(data[:, 1], device=device, dtype=torch.long)
        yield x * (2.0 / 255.0) - 1.0, target


def evaluate(model, records, batch, device):
    model.eval()
    count = len(records)
    loss = correct = 0
    with torch.no_grad():
        for x, target in batches(records, np.arange(count), batch, device):
            logits = model(x)
            loss += F.cross_entropy(logits, target, reduction="sum").item()
            correct += (logits.argmax(dim=1) == target).sum().item()
    return loss / count, correct / count


def train_epoch(model, optimizer, records, order, batch, device):
    model.train()
    total = correct = 0.0
    for x, labels in batches(records, order, batch, device):
        optimizer.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
        total += loss.detach().item() * len(labels)
        correct += (logits.argmax(dim=1) == labels).sum().item()
    return total / len(order), correct / len(order)


def main():
    parser = argparse.ArgumentParser(description="Train the matching PyTorch reference")
    parser.add_argument("data", type=Path)
    parser.add_argument("--probe", type=Path, default=Path("build/probe"))
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    rng = np.random.default_rng(42)
    initial = subprocess.run(
        [args.probe.resolve(), "initial"], text=True, capture_output=True, check=True
    )
    model = AlexNetSmall().to(args.device)
    model.load_flat(np.fromstring(initial.stdout, sep=" ", dtype=np.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002, betas=(0.9, 0.999), eps=1e-8)
    train, val, test = [
        np.memmap(args.data / f"{split}.bin", dtype=np.uint8, mode="r").reshape(-1, 3074)
        for split in ("train", "val", "test")
    ]
    start = time.perf_counter()
    for epoch in range(args.epochs):
        optimizer.param_groups[0]["lr"] = (
            0.002 if epoch < args.epochs // 2 else 0.001 if epoch < args.epochs * 4 // 5 else 0.0004
        )
        loss, acc = train_epoch(
            model, optimizer, train, rng.permutation(len(train)), args.batch, args.device
        )
        vl, va = evaluate(model, val, args.batch, args.device)
        print(
            f"epoch={epoch + 1} train_loss={loss:.6g} train_acc={acc:.6g} "
            f"val_loss={vl:.6g} val_acc={va:.6g}"
        )
    print(f"training_with_validation_s={time.perf_counter() - start:.3f}")
    loss, acc = evaluate(model, test, args.batch, args.device)
    print(f"test_loss={loss:.6g} test_acc={acc:.6g}")


if __name__ == "__main__":
    main()
