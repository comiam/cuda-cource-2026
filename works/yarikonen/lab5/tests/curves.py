import csv
import sys
from pathlib import Path

import numpy as np
import torch
from reference import count, forward, images
from torch.nn import functional as F


@torch.no_grad()
def metrics(x, y, w):
    logits = torch.cat([forward((b.float() - 127.5) / 127.5, w)[2] for b in x.split(64)])
    return F.cross_entropy(logits.double(), y).item(), (logits.argmax(1) == y).sum().item() / len(y)


def load(path):
    if path.suffix == ".pt":
        return torch.load(path, weights_only=True).cuda()
    values = np.fromfile(path, np.float32, offset=8)
    assert len(values) == count
    return torch.from_numpy(values).cuda()


if __name__ == "__main__":
    path = Path(sys.argv[1])
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    train, val = images("train_split"), images("val_split")
    with (path / "loss.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["epoch", "model", "train_loss", "train_top1", "val_loss", "val_top1"])
        for epoch in range(1, 13):
            for name, ext in [("CUDA", "ckpt"), ("PyTorch", "pt")]:
                w = load(path / f"{epoch}.{ext}")
                row = [epoch, name, *metrics(*train, w), *metrics(*val, w)]
                writer.writerow(row)
                print(*row, flush=True)
                if epoch == 12:
                    print(name, "test", *metrics(*images("test"), w))
