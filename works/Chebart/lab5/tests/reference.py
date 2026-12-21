"""Сверка CUDA со слоями PyTorch и обучение эталонной сети."""

import argparse
import time
from pathlib import Path
from typing import BinaryIO, Callable

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

CONVOLUTIONS = [(3, 64, 3), (64, 192, 5), (192, 384, 3), (384, 256, 3), (256, 256, 3)]
POOL_AFTER = (0, 1, 4)
MAGIC = b"lab5-cnn-fp32-v2\x00"
RECORD_BYTES = 3074
BATCH = 3
TEST_INTERVAL = 4
DEFAULT_LEARNING_RATE = 0.03
MEAN = (0.50704209, 0.48662090, 0.44129163)
STDDEV = (0.26725826, 0.25643578, 0.27614625)


class Cnn(nn.Module):
    """Эталон с тем же порядком параметров и активаций."""

    def __init__(self) -> None:
        super().__init__()
        self.convs = nn.ModuleList(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel, padding=kernel // 2)
            for in_channels, out_channels, kernel in CONVOLUTIONS
        )
        self.hidden = nn.Linear(4096, 512)
        self.norm = nn.LayerNorm(512, eps=1e-5)
        self.middle = nn.Linear(512, 256)
        self.output = nn.Linear(256, 100)

    def initialize(self) -> None:
        for layer in list(self.convs) + [self.hidden, self.middle, self.output]:
            nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def activations(self, images: Tensor) -> list[Tensor]:
        outputs = []
        values = images
        for index, conv in enumerate(self.convs):
            values = F.relu(conv(values))
            if index in POOL_AFTER:
                values = F.max_pool2d(values, kernel_size=2, stride=2)
            outputs.append(values)

        dense = self.hidden(values.flatten(1))
        normalized = F.relu(self.norm(dense))
        middle = F.relu(self.middle(normalized))
        return outputs + [dense, normalized, middle, self.output(middle)]

    def forward(self, images: Tensor) -> Tensor:
        return self.activations(images)[-1]


def copy_parameters(model: Cnn, flat: Tensor) -> None:
    offset = 0
    with torch.no_grad():
        for parameter in model.parameters():
            end = offset + parameter.numel()
            parameter.copy_(flat[offset:end].reshape_as(parameter))
            offset = end
    if offset != flat.numel():
        raise ValueError("Размер набора параметров отличается от архитектуры")


def read_tensor(stream: BinaryIO, shape: tuple[int, ...]) -> Tensor:
    count = int(np.prod(shape))
    array = np.frombuffer(stream.read(count * 4), dtype="<f4").copy()
    return torch.from_numpy(array.reshape(shape))


def compare(name: str, actual: Tensor, expected: Tensor, atol: float = 3e-5) -> None:
    torch.testing.assert_close(actual, expected.detach(), atol=atol, rtol=3e-4)
    print(f"{name}: max_abs={(actual - expected.detach()).abs().max().item():.7g}")


def finite_difference(
    fn: Callable[[], Tensor], parameter: Tensor, index: int, step: float = 1e-5
) -> float:
    with torch.no_grad():
        flat = parameter.view(-1)
        original = flat[index].item()
        flat[index] = original + step
        positive = fn().item()
        flat[index] = original - step
        negative = fn().item()
        flat[index] = original
    return (positive - negative) / (2 * step)


def compare_finite_difference(name: str, numerical: float, analytical: float) -> None:
    np.testing.assert_allclose(analytical, numerical, atol=3e-5, rtol=8e-4)
    print(f"finite difference {name}: abs={abs(numerical - analytical):.7g}")


def check_model(stream: BinaryIO) -> None:
    model = Cnn()
    images = read_tensor(stream, (BATCH, 3, 32, 32))
    labels = torch.tensor([2, 70, 99])
    count = sum(param.numel() for param in model.parameters())
    assert count == 4_703_908
    initial = read_tensor(stream, (count,))
    copy_parameters(model, initial)

    values = model.activations(images)
    names = [
        "conv1",
        "conv2",
        "conv3",
        "conv4",
        "conv5",
        "linear1",
        "norm_relu",
        "linear2_relu",
        "logits",
    ]
    for name, value in zip(names, values, strict=True):
        compare(name, read_tensor(stream, tuple(value.shape)), value)

    logits = values[-1]
    logits.retain_grad()
    loss = F.cross_entropy(logits, labels)
    loss.backward()

    compare("probabilities", read_tensor(stream, (BATCH, 100)), logits.softmax(dim=1))
    compare("logit gradients", read_tensor(stream, (BATCH, 100)), logits.grad)
    gradients = read_tensor(stream, (count,))
    reference = torch.cat([param.grad.flatten() for param in model.parameters()])
    compare("all parameter gradients", gradients, reference)
    compare("mean loss", read_tensor(stream, (1,)), loss.view(1))

    torch.optim.SGD(model.parameters(), lr=DEFAULT_LEARNING_RATE).step()
    updated = torch.cat([parameter.detach().flatten() for parameter in model.parameters()])
    compare("SGD step", read_tensor(stream, (count,)), updated)
    copy_parameters(model, initial)

    offset = 0
    selected = ["convs.0.weight", "norm.weight", "output.weight"]
    model.double()

    def objective() -> Tensor:
        return F.cross_entropy(model(images.double()), labels)

    for name, parameter in model.named_parameters():
        if name in selected:
            index = parameter.grad.abs().argmax().item()
            numerical = finite_difference(fn=objective, parameter=parameter, index=index)
            compare_finite_difference(name, numerical, gradients[offset + index].item())
        offset += parameter.numel()


def check_layer_norm(stream: BinaryIO, features: int) -> None:
    shape = (3, features)
    images = read_tensor(stream, shape).requires_grad_()
    gamma = read_tensor(stream, (features,)).requires_grad_()
    beta = read_tensor(stream, (features,)).requires_grad_()
    upstream = read_tensor(stream, shape)
    output = F.layer_norm(images, (features,), weight=gamma, bias=beta, eps=1e-5)
    (output * upstream).sum().backward()
    compare("standalone LayerNorm", read_tensor(stream, shape), output)
    dx = read_tensor(stream, shape)
    dgamma = read_tensor(stream, (features,))
    dbeta = read_tensor(stream, (features,))
    compare("LayerNorm dx", dx, images.grad)
    compare("LayerNorm dgamma", dgamma, gamma.grad)
    compare("LayerNorm dbeta", dbeta, beta.grad)

    variance, mean = torch.var_mean(images, dim=1, correction=0, keepdim=True)
    inverse = torch.rsqrt(variance + 1e-5)
    compare("LayerNorm normalized", read_tensor(stream, shape), (images - mean) * inverse)
    compare("LayerNorm inverse stddev", read_tensor(stream, (3, 1)), inverse)
    if features != 7:
        return

    x64, g64, b64 = (tensor.detach().double() for tensor in (images, gamma, beta))

    def objective() -> Tensor:
        return (F.layer_norm(x64, (features,), weight=g64, bias=b64, eps=1e-5) * upstream).sum()

    cases = [
        ("LayerNorm dx", x64, dx, 1),
        ("LayerNorm dgamma", g64, dgamma, 2),
        ("LayerNorm dbeta", b64, dbeta, 3),
    ]
    for name, parameter, gradient, index in cases:
        numerical = finite_difference(fn=objective, parameter=parameter, index=index)
        compare_finite_difference(name, numerical, gradient.flatten()[index].item())


def check_extreme_loss(stream: BinaryIO) -> None:
    logits = read_tensor(stream, (4, 100)).requires_grad_()
    labels = torch.tensor([99, 1, 0, 99])
    probabilities = read_tensor(stream, (4, 100))
    compare("extreme softmax", probabilities, logits.softmax(dim=1))
    compare("probability sums", probabilities.sum(dim=1), torch.ones(4))
    loss = F.cross_entropy(logits, labels)
    loss.backward()
    gradients = read_tensor(stream, (4, 100))
    compare("extreme backward", gradients, logits.grad)
    actual_loss = read_tensor(stream, (1,))
    assert torch.isfinite(actual_loss).all()
    compare("extreme loss", actual_loss, loss.view(1))

    logits64 = logits.detach().double()

    def objective() -> Tensor:
        return F.cross_entropy(logits64, labels)

    selected_indices = (0, 99, 101)
    for index in selected_indices:
        numerical = finite_difference(fn=objective, parameter=logits64, index=index)
        compare_finite_difference(
            f"cross-entropy [{index}]", numerical, gradients.flatten()[index].item()
        )


def read_dataset(path: Path) -> tuple[Tensor, Tensor]:
    records = np.fromfile(path, dtype=np.uint8).reshape(-1, RECORD_BYTES)
    pixels = records[:, 2:].copy().reshape(-1, 3, 32, 32)
    return torch.from_numpy(pixels), torch.from_numpy(records[:, 1].astype(np.int64))


def crop_and_flip(images: Tensor, offsets: Tensor, flip: Tensor) -> Tensor:
    padded = F.pad(images, (4, 4, 4, 4), mode="reflect")
    coordinates = torch.arange(32, device=images.device)
    rows = offsets[0, :, None, None] + coordinates.view(1, 32, 1)
    cols = offsets[1, :, None, None] + torch.where(
        flip[:, None, None], 31 - coordinates, coordinates
    )
    batch = torch.arange(len(images), device=images.device).view(-1, 1, 1)
    return padded.permute(0, 2, 3, 1)[batch, rows, cols].permute(0, 3, 1, 2)


def normalize(images: Tensor, mean: Tensor, stddev: Tensor) -> Tensor:
    return (images / 255.0 - mean) / stddev


def check_preprocessing(stream: BinaryIO) -> None:
    # На каждое из 81 окон приходится по два направления.
    count = 9 * 9 * 2
    shape = (count, 3, 32, 32)
    pixels = np.frombuffer(stream.read(int(np.prod(shape))), dtype=np.uint8).copy()
    images = torch.from_numpy(pixels.reshape(shape)).float()
    index = torch.arange(count)
    order = count - 1 - index
    offsets = torch.stack((index // 18, index // 2 % 9))
    flip = index % 2 == 1
    crops = crop_and_flip(images[order], offsets=offsets, flip=flip)
    mean = torch.tensor(MEAN).view(3, 1, 1)
    stddev = torch.tensor(STDDEV).view(3, 1, 1)

    modes = ("CPU", "GPU")
    for mode in modes:
        compare(
            mode + " crop",
            read_tensor(stream, shape),
            normalize(crops, mean=mean, stddev=stddev),
            atol=5e-7,
        )
        compare(
            mode + " eval input",
            read_tensor(stream, shape),
            normalize(images, mean=mean, stddev=stddev),
            atol=5e-7,
        )


def score(
    model: Cnn,
    data: tuple[Tensor, Tensor],
    order: Tensor,
    batch_size: int,
    precision: str = "fp32",
    optimizer: torch.optim.Optimizer | None = None,
    flip_rng: torch.Generator | None = None,
    crop_rng: torch.Generator | None = None,
) -> tuple[float, float]:
    model.train(optimizer is not None)
    pixels, labels = data
    device = next(model.parameters()).device
    mean = torch.tensor(MEAN, device=device).view(3, 1, 1)
    stddev = torch.tensor(STDDEV, device=device).view(3, 1, 1)
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), device=device, dtype=torch.int64)
    with torch.set_grad_enabled(optimizer is not None):
        for indices in order.split(batch_size):
            images = pixels[indices].to(device=device, dtype=torch.float32)
            if optimizer is not None:
                offsets = torch.randint(0, 9, (2, len(indices)), generator=crop_rng, device=device)
                flip = torch.rand(len(indices), generator=flip_rng, device=device) < 0.5
                images = crop_and_flip(images, offsets=offsets, flip=flip)
                optimizer.zero_grad(set_to_none=True)
            images = normalize(images, mean=mean, stddev=stddev)
            images = images.contiguous(memory_format=torch.channels_last)
            targets = labels[indices].to(device=device)
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=precision == "bf16"
            ):
                logits = model(images)
            loss = F.cross_entropy(logits.float(), targets)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            loss_sum += loss.detach() * targets.numel()
            correct += (logits.detach().argmax(dim=1) == targets).sum()
    loss = loss_sum.item() / order.numel()
    if not np.isfinite(loss):
        raise ValueError("Loss содержит NaN или Inf")
    return loss, correct.item() / order.numel()


def initialize_model(device: str, initial: Path | None) -> Cnn:
    model = Cnn().to(device=device, memory_format=torch.channels_last)
    if initial is None:
        model.initialize()
        return model

    checkpoint = initial.read_bytes()
    if not checkpoint.startswith(MAGIC):
        raise ValueError("Неверный формат начального чекпоинта")

    parameters = np.frombuffer(checkpoint[len(MAGIC) :], dtype="<f4").copy()
    copy_parameters(model, torch.from_numpy(parameters))
    return model


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    model = initialize_model(device=args.device, initial=args.initial)

    training = read_dataset(args.training)
    validation = read_dataset(args.validation)
    test = read_dataset(args.test)

    optimizer = torch.optim.SGD(model.parameters(), lr=args.rate)
    order_rng = torch.Generator().manual_seed(args.seed)
    flip_rng = torch.Generator(device=args.device).manual_seed(43)
    crop_rng = torch.Generator(device=args.device).manual_seed(44)

    training_order = torch.arange(training[1].numel())
    validation_order = torch.arange(validation[1].numel())
    test_order = torch.arange(test[1].numel())

    training_seconds = 0.0

    for epoch in range(args.epochs):
        order = torch.randperm(training[1].numel(), generator=order_rng)
        start = time.perf_counter()
        score(
            model,
            training,
            order,
            batch_size=args.batch_size,
            precision=args.precision,
            optimizer=optimizer,
            flip_rng=flip_rng,
            crop_rng=crop_rng,
        )
        epoch_seconds = time.perf_counter() - start
        training_seconds += epoch_seconds

        loss, accuracy = score(
            model, training, training_order, batch_size=args.batch_size, precision=args.precision
        )
        val_loss, val_accuracy = score(
            model,
            validation,
            validation_order,
            batch_size=args.batch_size,
            precision=args.precision,
        )

        completed = epoch + 1
        line = (
            f"epoch={completed} lr={args.rate:.6g} epoch_ms={epoch_seconds * 1000:.3f} "
            f"train_loss={loss:.6g} train_top1={accuracy:.6g} "
            f"validation_loss={val_loss:.6g} validation_top1={val_accuracy:.6g}"
        )

        final_epoch = completed == args.epochs
        if final_epoch:
            torch.save(model.state_dict(), args.output)
            model.load_state_dict(
                torch.load(args.output, map_location=args.device, weights_only=True)
            )

        if completed % TEST_INTERVAL == 0 or final_epoch:
            test_loss, test_accuracy = score(
                model, test, test_order, batch_size=args.batch_size, precision=args.precision
            )
            line += f" test_loss={test_loss:.6g} test_top1={test_accuracy:.6g}"

        print(line, flush=True)

    print(f"training_ms={training_seconds * 1000:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    check = subcommands.add_parser("check")
    check.add_argument("dump", type=Path)
    training = subcommands.add_parser("train")
    paths = ("training", "validation", "test", "output")
    for option in paths:
        training.add_argument(f"--{option}", type=Path, required=True)
    training.add_argument("--initial", type=Path)
    training.add_argument("--device", default="cuda")
    training.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    training.add_argument("--epochs", type=int, default=20)
    training.add_argument("--batch-size", type=int, default=128)
    training.add_argument("--rate", type=float, default=DEFAULT_LEARNING_RATE)
    training.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    if args.command == "train":
        train(args)
        return

    with args.dump.open("rb") as stream:
        check_preprocessing(stream)
        check_model(stream)
        check_layer_norm(stream, features=7)
        check_layer_norm(stream, features=512)
        check_extreme_loss(stream)
        if stream.read(1):
            raise ValueError("Необработанные данные после тензоров")


if __name__ == "__main__":
    main()
