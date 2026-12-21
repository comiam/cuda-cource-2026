import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from reference import count, forward, images, root
from torch.nn import functional as F


@torch.no_grad()
def check(split, weights, output, folder):
    log = subprocess.check_output(
        [
            str(Path("build/submission").resolve()),
            "--input",
            str(folder / f"{split}.bin"),
            "--output",
            str(output),
        ],
        text=True,
    )
    cuda_loss = float(re.search(r"loss=(\S+)", log)[1])
    cuda_pred = np.loadtxt(output, dtype=np.int64, ndmin=1)
    x, y = images(split)
    logits = torch.cat([forward((b.float() - 127.5) / 127.5, weights)[2] for b in x.split(64)])
    loss = F.cross_entropy(logits.double(), y).item()
    pred = logits.argmax(1).cpu().numpy()
    matches = int((pred == cuda_pred).sum())
    hits = int((pred == y.cpu().numpy()).sum())
    print(
        f"{split}: predictions {matches}/{len(y)}, correct {hits}, CUDA loss {cuda_loss}, torch loss {loss:.9f}"
    )
    np.testing.assert_array_equal(pred, cuda_pred)
    assert abs(loss - cuda_loss) < 1e-5


if __name__ == "__main__":
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else root
    params = np.fromfile(folder / "model.ckpt", np.float32, offset=8)
    assert params.size == count
    weights = torch.from_numpy(params).cuda()
    with TemporaryDirectory() as tmp:
        for name in ["train_split", "val_split", "test"]:
            check(name, weights, Path(tmp) / "pred.txt", folder)
