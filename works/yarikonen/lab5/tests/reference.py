import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

root = Path("build/cifar-100-binary")
shapes = [
    (16, 3, 3, 3),
    (32, 16, 3, 3),
    (48, 32, 3, 3),
    (48, 48, 3, 3),
    (48, 48, 3, 3),
    (128, 768),
    (128,),
    (128,),
    (128, 128),
    (100, 128),
    (100,),
]
sizes = [int(np.prod(s)) for s in shapes]
count = sum(sizes)
torch.set_num_threads(2)


def forward(x, w):
    p = [v.view(s) for v, s in zip(w.split(sizes), shapes)]
    for i in range(5):
        x = F.relu(F.conv2d(x, p[i], padding=1))
        if i in (0, 1, 4):
            x = F.max_pool2d(x, 2)
    flat = x.flatten(1)
    z = F.linear(flat, p[5])
    norm = F.layer_norm(z, (128,))
    h = F.relu(norm * p[6] + p[7])
    h = F.relu(F.linear(h, p[8]))
    return flat, norm, F.linear(h, p[9], p[10])


def compare(name, a, b, tol=3e-5):
    err = (a - b).abs().max().item()
    print(name, err)
    assert err < tol


def finite(name, fn, x, grad, indices):
    eps = 1e-5
    errors = []
    for i in indices:
        y = x.detach().clone()
        y.view(-1)[i] += eps
        plus = fn(y).item()
        y.view(-1)[i] -= 2 * eps
        minus = fn(y).item()
        errors.append(abs((plus - minus) / (2 * eps) - grad.flatten()[i].item()))
    print(name, max(errors))
    assert max(errors) < 1e-4


def read(f, *shape):
    return (
        torch.from_numpy(np.fromfile(f, np.float32, count=int(np.prod(shape)))).double().view(shape)
    )


def check_step(f):
    n = 7
    w = read(f, count).requires_grad_()
    x = read(f, n, 3, 32, 32)
    y = torch.tensor([1, 22, 44, 55, 66, 77, 99])
    h, norm, logits = forward(x, w)
    losses = F.cross_entropy(logits, y, reduction="none")
    logits.retain_grad()
    losses.mean().backward()
    compare("pool5", h, read(f, n, 768))
    compare("norm", norm, read(f, n, 128))
    compare("logits", logits, read(f, n, 100))
    compare("loss", losses, read(f, n))
    compare("dlogits", logits.grad, read(f, n, 100))
    grad = read(f, count)
    compare("network grad", w.grad, grad, 1e-4)
    finite(
        "network finite",
        lambda v: F.cross_entropy(forward(x, v)[2], y),
        w,
        grad,
        [0, 450, 69000, count - 105, count - 1],
    )
    return logits.detach(), grad


def check_ops(f):
    x, dy = read(f, 3, 128).requires_grad_(), read(f, 3, 128)
    g, b = read(f, 128).requires_grad_(), read(f, 128).requires_grad_()
    h = F.layer_norm(x, (128,), g, b).relu()
    h.backward(dy)
    compare("LN", h, read(f, 3, 128))
    dx = read(f, 3, 128)
    compare("dx", x.grad, dx)
    dg = read(f, 128)
    compare("dg", g.grad, dg)
    db = read(f, 128)
    compare("db", b.grad, db)
    finite(
        "LN finite",
        lambda v: (F.layer_norm(v, (128,), g, b).relu() * dy).sum(),
        x,
        dx,
        [1, 24, 275],
    )
    finite(
        "gamma finite", lambda v: (F.layer_norm(x, (128,), v, b).relu() * dy).sum(), g, dg, [2, 105]
    )
    finite(
        "beta finite", lambda v: (F.layer_norm(x, (128,), g, v).relu() * dy).sum(), b, db, [9, 79]
    )
    z = read(f, 3, 100).requires_grad_()
    y = torch.tensor([1, 30, 99])
    loss = F.cross_entropy(z, y, reduction="none")
    loss.mean().backward()
    compare("CE", loss, read(f, 3))
    dz = read(f, 3, 100)
    compare("dCE", z.grad, dz)
    finite("CE finite", lambda v: F.cross_entropy(v, y), z, dz, [0, 1, 112, 299])


def images(split):
    records = np.fromfile(root / (split + ".bin"), np.uint8).reshape(-1, 3074)
    x = torch.from_numpy(records[:, 2:].copy()).cuda().view(-1, 3, 32, 32)
    y = torch.from_numpy(records[:, 1].copy()).cuda().long()
    return x, y


def train():
    torch.manual_seed(42)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    w = (
        torch.from_numpy(np.fromfile("build/step.bin", np.float32, count=count))
        .cuda()
        .requires_grad_()
    )
    opt = torch.optim.Adam([w], lr=0.001)
    x, y = images("train_split")
    history = Path(sys.argv[2] if len(sys.argv) > 2 else "build/aligned")
    order = np.fromfile(history / "order.bin", np.int32).reshape(12, len(x))
    elapsed = 0.0
    for epoch, indices in enumerate(order, 1):
        assert np.array_equal(np.sort(indices), np.arange(len(x)))
        ids_epoch = torch.from_numpy(indices).long().cuda()
        torch.cuda.synchronize()
        start = perf_counter()
        for ids in ids_epoch.split(64):
            inputs = (x[ids].float() - 127.5) / 127.5
            opt.zero_grad()
            logits = forward(inputs, w)[2]
            loss = F.cross_entropy(logits, y[ids])
            loss.backward()
            if epoch == 1 and not opt.state:
                assert (
                    inputs.dtype
                    == w.dtype
                    == logits.dtype
                    == loss.dtype
                    == w.grad.dtype
                    == torch.float32
                )
                print(
                    "training FP32, TF32:",
                    torch.backends.cudnn.allow_tf32,
                    torch.backends.cuda.matmul.allow_tf32,
                )
            opt.step()
        torch.cuda.synchronize()
        elapsed += perf_counter() - start
        torch.save(w.detach().cpu(), history / f"{epoch}.pt")
    print("seconds", elapsed)
    with torch.no_grad():
        for split in ["train_split", "val_split", "test"]:
            x, y = images(split)
            logits = torch.cat(
                [forward((batch.float() - 127.5) / 127.5, w)[2] for batch in x.split(64)]
            )
            print(
                split,
                F.cross_entropy(logits, y).item(),
                (logits.argmax(1) == y).float().mean().item(),
            )


if __name__ == "__main__":
    with open("build/step.bin", "rb") as file:
        a = check_step(file)
        b = check_step(file)
        compare("grad change", a[1], b[1])
        check_ops(file)
    if "--train" in sys.argv:
        train()
