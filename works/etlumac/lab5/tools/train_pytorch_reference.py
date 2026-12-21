#!/usr/bin/env python3
"""Обучает ту же AlexNet-style CNN в PyTorch — библиотечный эталон той же
архитектуры при сопоставимых условиях (отдельное требование задания "Как
проверить модель": "Сравните с библиотечным эталоном той же архитектуры при
сопоставимых условиях", для ИТОГОВЫХ результатов обучения — не то же самое,
что tools/compare_with_pytorch.py, который сверяет один forward/backward на
уже обученных весах).

Те же train/val/test файлы, те же гиперпараметры, что в include/common.h
(seed, batch_size, epochs, lr + step-decay schedule, SGD momentum) — чтобы
корректно сравнить итоговые train/val/test loss и top-1 accuracy с нашей
CUDA-реализацией.

Чем отличается от нашей реализации (намеренно, не портит сравнение):
  - PyTorch autograd вместо нашего ручного backward (поэлементная сверка
    градиентов на одном батче — отдельно в tools/compare_with_pytorch.py,
    здесь сравниваются только итоговые числа после полного обучения);
  - инициализация весов — по умолчанию в PyTorch (Kaiming-uniform для
    Conv2d/Linear), а не наша Kaiming/He-normal с seed=42 — распределение
    не идентичное, но тоже "разумная" инициализация; сравнение по
    задумке — про итоговое качество после обучения, а не про стартовую
    точку;
  - порядок перемешивания батчей — свой (PyTorch DataLoader), не наш
    ShuffleEpoch, хотя оба детерминированы заданным seed.

Запуск (нужен тот же train/val/test, что и у нашей реализации):
  python3 tools/train_pytorch_reference.py data/train.bin data/val.bin data/test.bin
"""

import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

IMAGE_CHANNELS = 3
IMAGE_SIZE = 32
NUM_CLASSES = 100
RECORD_BYTES = 2 + IMAGE_CHANNELS * IMAGE_SIZE * IMAGE_SIZE  # 3074

CHANNEL_MEAN = np.array([0.5071, 0.4865, 0.4409], dtype=np.float32)
CHANNEL_STD = np.array([0.2673, 0.2564, 0.2762], dtype=np.float32)

# --- Гиперпараметры — должны 1-в-1 совпадать с include/common.h ---
DEFAULT_SEED = 42
BATCH_SIZE = 64
EPOCHS = 15
LR = 0.001
MOMENTUM = 0.9
LR_DECAY_FACTOR = 5.0
LR_DECAY_EVERY = 6
LAYERNORM_EPS = 1e-5


class Cifar100Bin(Dataset):
    """Тот же штатный бинарный формат, что читает cifar100_data.cu: запись
    3074 байта — coarse-метка, fine-метка, затем 1024xR, 1024xG, 1024xB."""

    def __init__(self, path):
        with open(path, "rb") as f:
            raw = f.read()
        assert len(raw) % RECORD_BYTES == 0, f"{path}: длина не кратна {RECORD_BYTES}"
        n = len(raw) // RECORD_BYTES
        buf = np.frombuffer(raw, dtype=np.uint8).reshape(n, RECORD_BYTES)
        self.fine_labels = buf[:, 1].astype(np.int64).copy()
        pixels = (
                buf[:, 2:]
                .reshape(n, IMAGE_CHANNELS, IMAGE_SIZE, IMAGE_SIZE)
                .astype(np.float32)
                / 255.0
        )
        mean = CHANNEL_MEAN.reshape(1, 3, 1, 1)
        std = CHANNEL_STD.reshape(1, 3, 1, 1)
        self.images = ((pixels - mean) / std).copy()

    def __len__(self):
        return len(self.fine_labels)

    def __getitem__(self, idx):
        return self.images[idx], self.fine_labels[idx]


class Lab5Net(nn.Module):
    """Архитектура — см. src/model.cu::Forward и tools/compare_with_pytorch.py."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(IMAGE_CHANNELS, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 192, 5, padding=2)
        self.conv3 = nn.Conv2d(192, 384, 3, padding=1)
        self.conv4 = nn.Conv2d(384, 256, 3, padding=1)
        self.conv5 = nn.Conv2d(256, 256, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.linear1 = nn.Linear(256 * 4 * 4, 512)
        self.ln = nn.LayerNorm(512, eps=LAYERNORM_EPS)
        self.linear2 = nn.Linear(512, 256)
        self.linear3 = nn.Linear(256, NUM_CLASSES)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = self.pool(F.relu(self.conv5(x)))
        x = x.flatten(1)
        x = self.linear1(x)
        x = self.ln(x)
        x = F.relu(x)
        x = self.linear2(x)
        x = F.relu(x)
        x = self.linear3(x)
        return x


def evaluate(model, loader, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            total_loss += F.cross_entropy(logits, y, reduction="sum").item()
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += y.size(0)
    return total_loss / total, correct / total


def main():
    if len(sys.argv) != 4:
        print(f"Использование: {sys.argv[0]} <train.bin> <val.bin> <test.bin>")
        sys.exit(1)
    train_path, val_path, test_path = sys.argv[1:4]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device}")

    torch.manual_seed(DEFAULT_SEED)

    train_ds = Cifar100Bin(train_path)
    val_ds = Cifar100Bin(val_path)
    test_ds = Cifar100Bin(test_path)
    print(f"train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")

    g = torch.Generator()
    g.manual_seed(DEFAULT_SEED)
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, generator=g, drop_last=False
    )
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = Lab5Net().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)

    start = time.time()
    lr = LR
    for epoch in range(EPOCHS):
        # Та же схема step-decay, что в src/main.cu::RunTrain: делим на
        # lr_decay_factor каждые lr_decay_every_epochs эпох, начиная не с
        # эпохи 0.
        if epoch > 0 and epoch % LR_DECAY_EVERY == 0:
            lr /= LR_DECAY_FACTOR
            for group in optimizer.param_groups:
                group["lr"] = lr

        model.train()
        epoch_loss, n_batches = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        print(
            f"Эпоха {epoch + 1}/{EPOCHS}: loss={epoch_loss / n_batches:.4f}, lr={lr:.5f}"
        )

    elapsed = time.time() - start
    print(f"Время обучения (PyTorch, {device}): {elapsed:.1f} с")

    train_eval_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False)
    train_loss, train_acc = evaluate(model, train_eval_loader, device)
    val_loss, val_acc = evaluate(model, val_loader, device)
    test_loss, test_acc = evaluate(model, test_loader, device)
    print(f"train: loss={train_loss:.4f}  accuracy={train_acc:.4f}")
    print(f"val:   loss={val_loss:.4f}  accuracy={val_acc:.4f}")
    print(f"test:  loss={test_loss:.4f}  accuracy={test_acc:.4f}")


if __name__ == "__main__":
    main()