"""Generate a compact Markdown results appendix using only observed logs."""

import csv
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def values(path, prefix):
    for line in reversed(path.read_text().splitlines()):
        if line.startswith(prefix):
            return dict(re.findall(r"(\w+)=([\d.eE+-]+)", line))
    raise ValueError(f"missing {prefix} in {path}")


def table(rows, fields):
    lines = ["| " + " | ".join(fields) + " |", "| " + " | ".join(["---"] * len(fields)) + " |"]
    lines.extend("| " + " | ".join(str(r.get(f, "—")) for f in fields) + " |" for r in rows)
    return "\n".join(lines)


def main():
    train, test, ref = (RESULTS / f"{name}.log" for name in ("train", "eval", "reference"))

    def metrics(log, test_metrics):
        selected = values(log, "checkpoint_epoch=")
        epoch = selected["checkpoint_epoch"]
        prefix = f"epoch={epoch} "
        return {**values(log, prefix), **selected, **test_metrics, **values(log, "training_ms=")}

    cuda = metrics(train, values(test, "test_count="))
    pytorch = metrics(ref, values(ref, "test_loss="))
    bench = list(csv.DictReader((RESULTS / "bench.csv").open()))
    affine = list(csv.DictReader((RESULTS / "affine.csv").open()))
    assert len(bench) == 2 and len(affine) == 2
    training = [{"mode": "CUDA", **cuda}, {"mode": "PyTorch", **pytorch}]
    fields = [
        "mode",
        "checkpoint_epoch",
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
        "test_loss",
        "test_accuracy",
        "training_ms",
    ]
    timing = table(bench, list(bench[0]))
    affine_timing = table(affine, list(affine[0]))
    step_speed = float(bench[0]["median_step_ms"]) / float(bench[1]["median_step_ms"])
    op_speed = float(affine[0]["mean_affine_ms"]) / float(affine[1]["mean_affine_ms"])
    stage_keys = ("transfer_ms", "forward_ms", "backward_ms", "update_ms")
    stage = max(stage_keys, key=lambda k: float(bench[1][k]))
    checks = (RESULTS / "check.log").read_text()
    assert "0 failures" in checks
    scan_lines = [s for s in checks.splitlines() if s.startswith("compaction n=")]
    learned = all(
        float(row["val_accuracy"]) > 0.01 and float(row["val_loss"]) < math.log(100)
        for row in training
    )
    status = (
        "Обе реализации превысили baseline случайного угадывания на validation."
        if learned
        else "На validation наблюдается вырождение минимум одной реализации."
    )
    result = [
        "# Результаты измерений",
        "Все численные значения ниже получены из журналов запусков.",
        "## Проверки",
        "Автоматические тесты завершились с 0 ошибок. [Журнал](check.log).",
        "## Обучение CIFAR-100",
        table(training, fields),
        status,
        "## Профилирование и оптимизация",
        timing,
        affine_timing,
        f"Ускорение bias + ReLU: **{op_speed:.3f}×**; полного шага: **{step_speed:.3f}×**.",
        f"Наиболее длительная измеренная GPU-стадия fused-варианта: `{stage}`.",
        "Размер буферов не включает служебные выделения библиотек и CUDA-контекст. "
        "process_delta_bytes — изменение свободной памяти GPU за запуск варианта, а не точный пик.",
        "## Scan",
        "\n".join(f"- `{line}`" for line in scan_lines),
        "## Артефакты",
        "\n".join(
            f"- [{name}]({name})"
            for name in (
                "environment.txt",
                "check.log",
                "bench.csv",
                "affine.csv",
                "train.log",
                "eval.log",
                "reference.log",
                "profile.log",
                "nsys.txt",
            )
            if (RESULTS / name).is_file()
        ),
    ]
    (RESULTS / "README.md").write_text("\n\n".join(result) + "\n")
    if not learned:
        raise SystemExit(status)


if __name__ == "__main__":
    main()
