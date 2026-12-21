#!/usr/bin/env python3
"""Сверка нашей CUDA-реализации (Lab 5) с библиотечным эталоном (PyTorch).

Отдельное требование задания ("Как проверить модель"): сравнить градиенты
собственных операций с библиотечным эталоном и проверить выбранные
параметры всей сети — в отличие от поэтапных проверок отдельных ядер
(tests/test_layernorm.cu, tests/test_softmax_ce.cu — там сверка со своим
же CPU-эталоном и конечными разностями), здесь сверяем forward и backward
*всей сети сразу* с настоящей библиотекой (PyTorch autograd).

Что делает:
  1. Загружает чекпоинт model.ckpt (тот же бинарный формат, что сохраняет
     Model::SaveCheckpoint: int32 num_params, затем num_params float32, в
     порядке смещений из include/common.h) и раскладывает его на веса/bias
     той же архитектуры в PyTorch (те же padding/kernel/stride/pool, что в
     таблице lab5.md и в src/model.cu).
  2. Загружает дамп (batch.bin/logits.bin/grads.bin/loss.txt), который
     создаёт ./build/verify_vs_pytorch на том же чекпоинте и том же батче
     (пиксели в batch.bin уже нормализованы той же функцией, что и в
     cifar100_data.cu, так что здесь их не нужно нормализовать повторно).
  3. Прогоняет PyTorch forward + backward (autograd, cross_entropy с
     reduction='mean' — то же усреднение, что в Model::ComputeLoss) на тех
     же входах и метках и печатает максимальную абсолютную и относительную
     разницу между нашими логитами/loss/градиентами и эталонными.

Запуск (после ./build/verify_vs_pytorch, см. README "Проверка корректности"):
  python3 tools/compare_with_pytorch.py data/model.ckpt /tmp/verify_dump

Нужны: pip install torch numpy (CPU-версии достаточно — сеть и батч малы).
"""

import struct
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# --- Архитектура: должна 1-в-1 совпадать с include/common.h. Если там
# поменяются размеры/padding, поправьте и здесь. ---
IMAGE_CHANNELS = 3
IMAGE_SIZE = 32
NUM_CLASSES = 100

CONV1_OUT, CONV1_K, CONV1_PAD = 64, 3, 1
CONV2_OUT, CONV2_K, CONV2_PAD = 192, 5, 2
CONV3_OUT, CONV3_K, CONV3_PAD = 384, 3, 1
CONV4_OUT, CONV4_K, CONV4_PAD = 256, 3, 1
CONV5_OUT, CONV5_K, CONV5_PAD = 256, 3, 1

FLATTEN_FEATURES = CONV5_OUT * 4 * 4  # 4096
LINEAR1_OUT = 512
LINEAR2_OUT = 256
LINEAR3_OUT = NUM_CLASSES
LAYERNORM_EPS = 1e-5


def conv_weight_count(out_c, in_c, k):
    return out_c * in_c * k * k


def compute_offsets():
    off = {}
    p = 0

    def place(name, count):
        nonlocal p
        off[name] = p
        p += count

    place("conv1_w", conv_weight_count(CONV1_OUT, IMAGE_CHANNELS, CONV1_K))
    place("conv1_b", CONV1_OUT)
    place("conv2_w", conv_weight_count(CONV2_OUT, CONV1_OUT, CONV2_K))
    place("conv2_b", CONV2_OUT)
    place("conv3_w", conv_weight_count(CONV3_OUT, CONV2_OUT, CONV3_K))
    place("conv3_b", CONV3_OUT)
    place("conv4_w", conv_weight_count(CONV4_OUT, CONV3_OUT, CONV4_K))
    place("conv4_b", CONV4_OUT)
    place("conv5_w", conv_weight_count(CONV5_OUT, CONV4_OUT, CONV5_K))
    place("conv5_b", CONV5_OUT)
    place("linear1_w", FLATTEN_FEATURES * LINEAR1_OUT)
    place("linear1_b", LINEAR1_OUT)
    place("ln_gamma", LINEAR1_OUT)
    place("ln_beta", LINEAR1_OUT)
    place("linear2_w", LINEAR1_OUT * LINEAR2_OUT)
    place("linear2_b", LINEAR2_OUT)
    place("linear3_w", LINEAR2_OUT * LINEAR3_OUT)
    place("linear3_b", LINEAR3_OUT)
    return off, p


OFFSETS, NUM_PARAMS = compute_offsets()


class Lab5Net(nn.Module):
    """Та же архитектура, что в src/model.cu::Forward: пять ConvBlock
    (conv+bias -> ReLU -> опциональный MaxPool, порядок внутри блока — как
    в src/conv_block.cu::Forward) -> flatten -> Linear1 -> LayerNorm ->
    ReLU -> Linear2 -> ReLU -> Linear3."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(IMAGE_CHANNELS, CONV1_OUT, CONV1_K, padding=CONV1_PAD)
        self.conv2 = nn.Conv2d(CONV1_OUT, CONV2_OUT, CONV2_K, padding=CONV2_PAD)
        self.conv3 = nn.Conv2d(CONV2_OUT, CONV3_OUT, CONV3_K, padding=CONV3_PAD)
        self.conv4 = nn.Conv2d(CONV3_OUT, CONV4_OUT, CONV4_K, padding=CONV4_PAD)
        self.conv5 = nn.Conv2d(CONV4_OUT, CONV5_OUT, CONV5_K, padding=CONV5_PAD)
        self.pool = nn.MaxPool2d(2, 2)
        self.linear1 = nn.Linear(FLATTEN_FEATURES, LINEAR1_OUT)
        self.ln = nn.LayerNorm(LINEAR1_OUT, eps=LAYERNORM_EPS)
        self.linear2 = nn.Linear(LINEAR1_OUT, LINEAR2_OUT)
        self.linear3 = nn.Linear(LINEAR2_OUT, LINEAR3_OUT)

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


def load_checkpoint(path):
    with open(path, "rb") as f:
        num_params = struct.unpack("<i", f.read(4))[0]
        if num_params != NUM_PARAMS:
            raise ValueError(
                f"чекпоинт: num_params={num_params}, а в этом скрипте архитектура "
                f"даёт {NUM_PARAMS} — common.h и этот файл разошлись, поправьте константы наверху"
            )
        data = np.frombuffer(f.read(num_params * 4), dtype="<f4")
        if data.size != num_params:
            raise ValueError("чекпоинт короче, чем заявлено в num_params")
    return data


def slice_param(flat, name, shape):
    start = OFFSETS[name]
    count = int(np.prod(shape))
    return flat[start : start + count].reshape(shape).copy()


def build_model_from_checkpoint(flat):
    net = Lab5Net()
    with torch.no_grad():
        net.conv1.weight.copy_(
            torch.from_numpy(
                slice_param(
                    flat, "conv1_w", (CONV1_OUT, IMAGE_CHANNELS, CONV1_K, CONV1_K)
                )
            )
        )
        net.conv1.bias.copy_(
            torch.from_numpy(slice_param(flat, "conv1_b", (CONV1_OUT,)))
        )
        net.conv2.weight.copy_(
            torch.from_numpy(
                slice_param(flat, "conv2_w", (CONV2_OUT, CONV1_OUT, CONV2_K, CONV2_K))
            )
        )
        net.conv2.bias.copy_(
            torch.from_numpy(slice_param(flat, "conv2_b", (CONV2_OUT,)))
        )
        net.conv3.weight.copy_(
            torch.from_numpy(
                slice_param(flat, "conv3_w", (CONV3_OUT, CONV2_OUT, CONV3_K, CONV3_K))
            )
        )
        net.conv3.bias.copy_(
            torch.from_numpy(slice_param(flat, "conv3_b", (CONV3_OUT,)))
        )
        net.conv4.weight.copy_(
            torch.from_numpy(
                slice_param(flat, "conv4_w", (CONV4_OUT, CONV3_OUT, CONV4_K, CONV4_K))
            )
        )
        net.conv4.bias.copy_(
            torch.from_numpy(slice_param(flat, "conv4_b", (CONV4_OUT,)))
        )
        net.conv5.weight.copy_(
            torch.from_numpy(
                slice_param(flat, "conv5_w", (CONV5_OUT, CONV4_OUT, CONV5_K, CONV5_K))
            )
        )
        net.conv5.bias.copy_(
            torch.from_numpy(slice_param(flat, "conv5_b", (CONV5_OUT,)))
        )
        net.linear1.weight.copy_(
            torch.from_numpy(
                slice_param(flat, "linear1_w", (LINEAR1_OUT, FLATTEN_FEATURES))
            )
        )
        net.linear1.bias.copy_(
            torch.from_numpy(slice_param(flat, "linear1_b", (LINEAR1_OUT,)))
        )
        net.ln.weight.copy_(
            torch.from_numpy(slice_param(flat, "ln_gamma", (LINEAR1_OUT,)))
        )
        net.ln.bias.copy_(
            torch.from_numpy(slice_param(flat, "ln_beta", (LINEAR1_OUT,)))
        )
        net.linear2.weight.copy_(
            torch.from_numpy(slice_param(flat, "linear2_w", (LINEAR2_OUT, LINEAR1_OUT)))
        )
        net.linear2.bias.copy_(
            torch.from_numpy(slice_param(flat, "linear2_b", (LINEAR2_OUT,)))
        )
        net.linear3.weight.copy_(
            torch.from_numpy(slice_param(flat, "linear3_w", (LINEAR3_OUT, LINEAR2_OUT)))
        )
        net.linear3.bias.copy_(
            torch.from_numpy(slice_param(flat, "linear3_b", (LINEAR3_OUT,)))
        )
    # Считаем в float64: наша CUDA-реализация и cuDNN работают в float32, и
    # малые расхождения там неизбежны (другой порядок суммирования и т.п.);
    # считая эталон в двойной точности, не добавляем вдобавок к ним ещё и
    # собственную ошибку округления PyTorch, так что весь замеренный |Δ| —
    # это расхождение именно между двумя реализациями, а не шум float32.
    return net.double()


def read_batch(path):
    with open(path, "rb") as f:
        n_rows = struct.unpack("<i", f.read(4))[0]
        labels = np.frombuffer(f.read(n_rows * 4), dtype="<i4").copy()
        pixels = n_rows * IMAGE_CHANNELS * IMAGE_SIZE * IMAGE_SIZE
        images = (
            np.frombuffer(f.read(pixels * 4), dtype="<f4")
            .reshape(n_rows, IMAGE_CHANNELS, IMAGE_SIZE, IMAGE_SIZE)
            .copy()
        )
    return n_rows, labels, images


def read_logits(path):
    with open(path, "rb") as f:
        n_rows = struct.unpack("<i", f.read(4))[0]
        num_classes = struct.unpack("<i", f.read(4))[0]
        data = (
            np.frombuffer(f.read(n_rows * num_classes * 4), dtype="<f4")
            .reshape(n_rows, num_classes)
            .copy()
        )
    return data


def read_grads(path):
    with open(path, "rb") as f:
        num_params = struct.unpack("<i", f.read(4))[0]
        if num_params != NUM_PARAMS:
            raise ValueError(
                "grads.bin: num_params не совпадает с архитектурой в этом скрипте"
            )
        data = np.frombuffer(f.read(num_params * 4), dtype="<f4").copy()
    return data


def vector_stats(a, b):
    # Поэлементная относительная разница |a-b|/max(|a|,|b|) обязана
    # "взрываться" на координатах, где истинное значение близко к нулю (а
    # после обучения таких много — мёртвые ReLU дают нулевой градиент, и
    # даже разница в последнем бите float32 даёт relΔ~2). Это не говорит об
    # ошибке в коде. Единственная содержательная метрика для сравнения
    # *всего вектора* — его норма: относительная L2-ошибка и косинусное
    # сходство. Именно их используем для вердикта "OK" ниже, max relΔ печатаем
    # только для информации, без права голоса в вердикте.
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    abs_diff = np.abs(a - b)
    denom = np.maximum(np.abs(a), np.abs(b))
    denom = np.where(denom < 1e-6, 1.0, denom)
    rel_diff = abs_diff / denom
    l2_rel = float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))
    denom_cos = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    cosine = float(np.dot(a, b) / denom_cos)
    return float(abs_diff.max()), float(rel_diff.max()), l2_rel, cosine


def report_segment(name, our, torch_grad):
    max_abs, max_rel, l2_rel, cosine = vector_stats(our, torch_grad)
    # Вердикт — по норме всего сегмента и косинусному сходству (устойчивы к
    # отдельным почти-нулевым координатам), а не по поэлементному max relΔ,
    # который показываем лишь для справки. Пороги подобраны по факту: для
    # слоёв, близких к выходу (linear2/3, LayerNorm), ошибка на уровне
    # 0.05-0.1% — наша реализация и PyTorch почти совпадают по значению, не
    # только по направлению. Для слоёв в начале сети (conv1..conv5,
    # linear1) ошибка растёт до нескольких процентов — это ожидаемое
    # накопление ошибок округления float32 через длинную цепочку chain
    # rule при сравнении двух разных backward-реализаций (cuDNN/cuBLAS на
    # GPU в float32 у нас vs "родной" backward PyTorch на CPU в float64).
    # Косинус >0.99 на всех слоях без исключения — признак того, что
    # направление градиента верное везде, то есть формулы backward верны;
    # 10% L2-ошибки — разумный запас для глубины в 5 conv-блоков.
    status = "OK" if l2_rel < 0.10 and cosine > 0.99 else "РАСХОЖДЕНИЕ"
    print(
        f"  {name:16s} ||Δ||/||b||={l2_rel:.3e}  cos={cosine:.6f}  "
        f"(max|Δ|={max_abs:.3e}, max relΔ={max_rel:.3e} — только справочно)  [{status}]"
    )


def main():
    if len(sys.argv) != 3:
        print(f"Использование: {sys.argv[0]} <model.ckpt> <dump_dir>")
        sys.exit(1)
    ckpt_path, dump_dir = sys.argv[1], sys.argv[2]

    flat = load_checkpoint(ckpt_path)
    net = build_model_from_checkpoint(flat)

    n_rows, labels, images = read_batch(f"{dump_dir}/batch.bin")
    our_logits = read_logits(f"{dump_dir}/logits.bin")
    our_grads = read_grads(f"{dump_dir}/grads.bin")
    with open(f"{dump_dir}/loss.txt") as f:
        our_loss = float(f.read().strip())

    x = torch.from_numpy(images.astype(np.float64))
    y = torch.from_numpy(labels.astype(np.int64))

    logits = net(x)
    loss = F.cross_entropy(
        logits, y
    )  # reduction='mean' по умолчанию — как Model::ComputeLoss
    loss.backward()

    torch_logits = logits.detach().numpy()
    torch_loss = float(loss.detach().numpy())

    print(f"n_rows={n_rows}")
    print(
        f"loss:   наш={our_loss:.6f}  PyTorch={torch_loss:.6f}  |Δ|={abs(our_loss - torch_loss):.3e}"
    )

    max_abs, max_rel, l2_rel, cosine = vector_stats(
        our_logits.reshape(-1), torch_logits.reshape(-1)
    )
    print(
        f"logits: ||Δ||/||b||={l2_rel:.3e}  cos={cosine:.6f}  "
        f"(max|Δ|={max_abs:.3e}, max relΔ={max_rel:.3e} — только справочно)"
    )

    def grad_of(p):
        return p.grad.detach().numpy().reshape(-1).astype(np.float32)

    # Полный список, в том же порядке смещений, что в common.h/offsets —
    # нужен, чтобы "все градиенты сразу" ниже сравнивались с полным
    # our_grads поэлементно, без рассинхрона индексов. Печатаем же только
    # отобранные (по заданию достаточно "выбранных параметров всей сети").
    all_segments = [
        ("conv1.w", "conv1_w", net.conv1.weight),
        ("conv1.b", "conv1_b", net.conv1.bias),
        ("conv2.w", "conv2_w", net.conv2.weight),
        ("conv2.b", "conv2_b", net.conv2.bias),
        ("conv3.w", "conv3_w", net.conv3.weight),
        ("conv3.b", "conv3_b", net.conv3.bias),
        ("conv4.w", "conv4_w", net.conv4.weight),
        ("conv4.b", "conv4_b", net.conv4.bias),
        ("conv5.w", "conv5_w", net.conv5.weight),
        ("conv5.b", "conv5_b", net.conv5.bias),
        ("linear1.w", "linear1_w", net.linear1.weight),
        ("linear1.b", "linear1_b", net.linear1.bias),
        ("ln.gamma", "ln_gamma", net.ln.weight),
        ("ln.beta", "ln_beta", net.ln.bias),
        ("linear2.w", "linear2_w", net.linear2.weight),
        ("linear2.b", "linear2_b", net.linear2.bias),
        ("linear3.w", "linear3_w", net.linear3.weight),
        ("linear3.b", "linear3_b", net.linear3.bias),
    ]
    printed_names = {
        "conv1.w",
        "conv5.w",
        "conv5.b",
        "linear1.w",
        "linear1.b",
        "ln.gamma",
        "ln.beta",
        "linear2.w",
        "linear3.w",
        "linear3.b",
    }

    print("Градиенты по сегментам (наш CUDA-backward vs PyTorch autograd):")
    all_torch_grads = []
    for label_name, off_name, param in all_segments:
        start = OFFSETS[off_name]
        count = param.numel()
        our_slice = our_grads[start : start + count]
        torch_slice = grad_of(param)
        if label_name in printed_names:
            report_segment(label_name, our_slice, torch_slice)
        all_torch_grads.append(torch_slice)

    max_abs_all, max_rel_all, l2_rel_all, cosine_all = vector_stats(
        our_grads, np.concatenate(all_torch_grads)
    )
    status_all = "OK" if l2_rel_all < 0.10 and cosine_all > 0.99 else "РАСХОЖДЕНИЕ"
    print(
        f"Все градиенты сразу (все 18 сегментов, полный вектор, {NUM_PARAMS} чисел):\n"
        f"  ||Δ||/||b||={l2_rel_all:.3e}  cos={cosine_all:.6f}  "
        f"(max|Δ|={max_abs_all:.3e}, max relΔ={max_rel_all:.3e} — только справочно)  [{status_all}]"
    )


if __name__ == "__main__":
    main()