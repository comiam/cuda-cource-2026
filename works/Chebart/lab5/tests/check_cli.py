"""Проверка CLI или качества обучения на локальных парах train → eval."""

import argparse
import os
import subprocess
from pathlib import Path

import numpy as np

RECORD_BYTES = 3074
CHECKPOINT_MAGIC = b"lab5-cnn-fp32-v2\x00"
PARAMETERS = 4_703_908
MODES = ("eval", "train")


def run(binary: Path, args: list[str], expected: int = 0) -> str:
    result = subprocess.run(
        [binary] + args, capture_output=True, text=True, timeout=60, check=False
    )
    if result.returncode != expected:
        raise AssertionError(
            f"{args}: ожидался код {expected}, получен {result.returncode}\n"
            f"{result.stdout}{result.stderr}"
        )
    return result.stdout


def evaluate_pair(binary: Path, folder: Path) -> int:
    train_path = folder / "train.bin"
    test_path = folder / "test.bin"
    checkpoint = folder / "model.ckpt"
    predictions = folder / "predictions.txt"
    explicit = folder / "explicit.txt"
    errors = folder / "errors.txt"

    train_log = run(
        binary, ["--mode", "train", "--input", str(train_path), "--output", str(checkpoint)]
    )
    assert "test_loss=" not in train_log and "test_top1=" not in train_log
    print(train_log.splitlines()[-1])
    before = checkpoint.read_bytes()
    assert before.startswith(CHECKPOINT_MAGIC)
    assert len(before) == len(CHECKPOINT_MAGIC) + 4 * PARAMETERS
    assert checkpoint.is_file() and not checkpoint.is_symlink() and checkpoint.stat().st_nlink == 1

    eval_log = run(
        binary,
        ["--input", str(test_path), "--output", str(predictions), "--errors", str(errors)],
    )
    print(eval_log.strip())
    run(binary, ["--mode", "eval", "--input", str(test_path), "--output", str(explicit)])
    assert before == checkpoint.read_bytes()
    assert explicit.read_bytes() == predictions.read_bytes()
    assert all(line.isdecimal() and len(line) <= 2 for line in predictions.read_text().splitlines())

    test = np.fromfile(test_path, dtype=np.uint8).reshape(-1, RECORD_BYTES)
    predicted = np.loadtxt(predictions, dtype=int, ndmin=1)
    assert predicted.shape == test[:, 1].shape and ((0 <= predicted) & (predicted < 100)).all()

    # Замена меток должна влиять только на метрики и список ошибок.
    test_with_other_labels = test.copy()
    test_with_other_labels[:, 1] = (test[:, 1] + 1) % 100
    relabeled = folder / "relabeled.bin"
    test_with_other_labels.tofile(relabeled)
    run(binary, ["--input", str(relabeled), "--output", str(explicit)])
    assert explicit.read_bytes() == predictions.read_bytes()

    actual_errors = np.flatnonzero(predicted != test[:, 1])
    expected_text = "".join(f"{index}\n" for index in actual_errors)
    assert errors.read_text() == expected_text
    return int(actual_errors.size)


def check_quality(folder: Path, errors: int) -> bool:
    train = np.fromfile(folder / "train.bin", dtype=np.uint8).reshape(-1, RECORD_BYTES)
    test = np.fromfile(folder / "test.bin", dtype=np.uint8).reshape(-1, RECORD_BYTES)
    # При равенстве частот argmax выбирает первый класс, как в задании.
    constant = np.bincount(train[:, 1], minlength=100).argmax()
    maximum_errors = 0.2 * (constant != test[:, 1]).sum()
    print(
        f"{folder.name}: accuracy={1 - errors / len(test):.3f} "
        f"errors={errors} maximum_errors={maximum_errors:g}"
    )
    return errors <= maximum_errors


def check_test_schedule(binary: Path, folder: Path) -> None:
    train = str(folder / "train.bin")
    test = str(folder / "test.bin")
    output = str(folder / "schedule.ckpt")
    args = ["--mode", "train", "--input", train, "--test", test, "--epochs", "5"]
    log = run(binary, args + ["--output", output])

    # Четвёртая эпоха проверяет интервал, пятая — завершение между замерами.
    epochs = [line for line in log.splitlines() if line.startswith("epoch=")]
    assert len(epochs) == 5
    for epoch, line in enumerate(epochs, start=1):
        expected = epoch in (4, 5)
        assert ("test_loss=" in line) == expected
        assert ("test_top1=" in line) == expected

    run(binary, ["--input", train, "--test", test, "--output", output], expected=2)


def check_batch_average(binary: Path, source: Path, folder: Path) -> None:
    folder.mkdir(exist_ok=True)
    # В первом запуске заданный размер совпадает с фактическим. Так заметим
    # ошибочное деление на 128 даже при совпадении двух неполных батчей.
    cases = [
        (8, [(8, 8), (128, 32), (128, 3)]),
        (72, [(72, 72), (128, 72), (128, 32)]),
    ]
    for size, batches in cases:
        compare_update(source=source, binary=binary, folder=folder, size=size, batches=batches)


def compare_update(
    source: Path, binary: Path, folder: Path, size: int, batches: list[tuple[int, int]]
) -> None:
    # В синтетическом train всего 52 записи. Повторяем начало для проверки 32 + 32 + 8.
    records = (source.read_bytes() * 2)[: size * RECORD_BYTES]
    inputs = folder / f"batch-{size}.bin"
    inputs.write_bytes(records)

    weights = []
    for batch_size, micro_batch in batches:
        checkpoint = folder / f"batch-{size}-{batch_size}-{micro_batch}.ckpt"
        args = [
            "--mode",
            "train",
            "--input",
            str(inputs),
            "--output",
            str(checkpoint),
            "--epochs",
            "1",
            "--batch-size",
            str(batch_size),
            "--micro-batch-size",
            str(micro_batch),
        ]
        log = run(binary, args)
        assert "updates=1 " in log
        contents = checkpoint.read_bytes()
        assert contents.startswith(CHECKPOINT_MAGIC)
        weights.append(np.frombuffer(contents, dtype="<f4", offset=len(CHECKPOINT_MAGIC)))

    for result in weights[1:]:
        np.testing.assert_allclose(result, weights[0], atol=2e-6, rtol=1e-5)
    print(f"Шаг SGD совпадает при разбиении батча из {size} примеров")


def check_invalid_inputs(binary: Path, folder: Path, record: bytes) -> None:
    invalid_path = folder / "invalid.bin"
    output = folder / "output.txt"
    marker = b"output preserved\n"
    output.write_bytes(marker)
    cases = [b"", record[:-1], bytes([20]) + record[1:], record[:1] + bytes([100]) + record[2:]]
    for data in cases:
        invalid_path.write_bytes(data)
        for mode in MODES:
            run(
                binary,
                ["--mode", mode, "--input", str(invalid_path), "--output", str(output)],
                expected=2,
            )
            assert output.read_bytes() == marker

    invalid_path.write_bytes(record)
    checkpoint = folder / "model.ckpt"
    valid = (folder.parent / "color" / "model.ckpt").read_bytes()
    nan_bytes = np.array([np.nan], dtype="<f4").tobytes()
    bad_checkpoints = [
        None,
        b"",
        b"invalid weights",
        b"lab5-cnn-fp32-v1\x00" + bytes(142_468 * 4),
        valid[:-1],
        valid + b"\x00",
        valid[: len(CHECKPOINT_MAGIC)] + nan_bytes + valid[len(CHECKPOINT_MAGIC) + 4 :],
    ]
    for weights in bad_checkpoints:
        if weights is None:
            checkpoint.unlink(missing_ok=True)
        else:
            checkpoint.write_bytes(weights)
        run(binary, ["--input", str(invalid_path), "--output", str(output)], expected=2)
        assert output.read_bytes() == marker
    print("Коды неверных входов и чекпоинтов проверены")


def check_aliases(binary: Path, folder: Path, record: bytes) -> None:
    input_path = folder / "input.bin"
    input_path.write_bytes(record)
    checkpoint = folder / "model.ckpt"
    checkpoint.write_bytes(b"checkpoint preserved")
    args = ["--mode", "train", "--input", str(input_path), "--test", str(checkpoint)]
    run(binary, args + ["--output", str(checkpoint)], expected=1)

    for mode in MODES:
        run(
            binary,
            ["--mode", mode, "--input", str(input_path), "--output", str(input_path)],
            expected=1,
        )

    aliases = [("alias_input", input_path), ("alias_weights", checkpoint)]
    for name, target in aliases:
        alias = folder / name
        alias.unlink(missing_ok=True)
        alias.symlink_to(target)
        run(binary, ["--input", str(input_path), "--output", str(alias)], expected=1)
        alias.unlink()
        os.link(target, alias)
        run(binary, ["--input", str(input_path), "--output", str(alias)], expected=1)
        if target == input_path:
            run(
                binary,
                ["--mode", "train", "--input", str(input_path), "--output", str(alias)],
                expected=1,
            )
        alias.unlink()

    assert input_path.read_bytes() == record
    assert checkpoint.read_bytes() == b"checkpoint preserved"
    print("Совпадение путей, символические и жёсткие ссылки проверены")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("synthetic", type=Path)
    parser.add_argument(
        "--quality", action="store_true", help="проверить порог качества на каждой локальной паре"
    )
    args = parser.parse_args()
    binary = args.binary.resolve()
    synthetic = args.synthetic.resolve()

    pairs = ("color", "patch")
    failed = []
    for case in pairs:
        folder = synthetic / case
        errors = evaluate_pair(binary=binary, folder=folder)
        if args.quality and not check_quality(folder=folder, errors=errors):
            failed.append(case)

    if args.quality:
        if failed:
            raise SystemExit(f"Порог синтетической проверки не пройден: {', '.join(failed)}")
        return

    assert "CIFAR-100 binary" in run(binary, ["--help"])
    run(binary, [], expected=2)
    check_test_schedule(binary=binary, folder=synthetic / "color")
    check_batch_average(
        binary=binary, source=synthetic / "color" / "train.bin", folder=synthetic / "batch-average"
    )

    invalid = synthetic / "invalid"
    invalid.mkdir(exist_ok=True)
    record = (synthetic / "color" / "test.bin").read_bytes()[:RECORD_BYTES]
    check_invalid_inputs(binary=binary, folder=invalid, record=record)
    check_aliases(binary=binary, folder=invalid, record=record)
    print("Проверки CLI пройдены")


if __name__ == "__main__":
    main()
