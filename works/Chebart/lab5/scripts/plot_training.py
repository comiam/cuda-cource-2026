"""Графики loss и top-1 для CUDA и эталона PyTorch."""

import argparse
import csv
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

Series = list[tuple[str, str, list[dict[str, float]]]]


def read_epochs(path: Path) -> list[dict[str, float]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("epoch="):
            pairs = (field.split("=", maxsplit=1) for field in line.split())
            rows.append({key: float(value) for key, value in pairs})

    if not rows:
        raise ValueError(f"{path}: отсутствует история эпох")
    return rows


def write_epochs(path: Path, series: Series) -> None:
    columns = (
        "implementation",
        "epoch",
        "lr",
        "train_loss",
        "train_top1",
        "validation_loss",
        "validation_top1",
        "test_loss",
        "test_top1",
        "epoch_ms",
    )
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=columns,
            dialect="excel-tab",
            lineterminator="\n",
            extrasaction="ignore",
        )
        writer.writeheader()
        for name, _, rows in series:
            for row in rows:
                writer.writerow({**row, "implementation": name, "epoch": int(row["epoch"])})


def plot_epochs(axis: Axes, series: Series, split: str, metric: str, scale: int) -> None:
    key = f"{split}_{metric}"
    for name, color, rows in series:
        # Пропуски между замерами test не должны сдвигать точки по оси эпох.
        if split == "test":
            rows = [row for row in rows if key in row]

        axis.plot(
            [row["epoch"] for row in rows],
            [row[key] * scale for row in rows],
            color=color,
            linewidth=2,
            marker="o",
            markersize=7 if name == "CUDA" else 4,
            label=name,
        )

    axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
    axis.tick_params(labelbottom=True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(alpha=0.2)
    axis.margins(x=0.025)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", type=Path, required=True)
    parser.add_argument("--pytorch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tsv", type=Path)
    args = parser.parse_args()

    series = [
        ("CUDA", "#1766ad", read_epochs(args.cuda)),
        ("PyTorch", "#dc601a", read_epochs(args.pytorch)),
    ]
    splits = ["train", "validation"]
    if any("test_loss" in row for _, _, rows in series for row in rows):
        splits.append("test")

    figure = Figure(figsize=(11, 3 * len(splits)), layout="constrained")
    axes = figure.subplots(nrows=len(splits), ncols=2, sharex=True, sharey="col")

    metrics = [("loss", 1, "Cross-entropy"), ("top1", 100, "Top-1, %")]
    for row, split in enumerate(splits):
        for column, (metric, scale, title) in enumerate(metrics):
            axis = axes[row, column]
            axis.set_title(f"{split.capitalize()} · {title}", loc="left", fontweight="bold")
            plot_epochs(axis, series, split=split, metric=metric, scale=scale)

    for axis in axes[-1]:
        axis.set_xlabel("Эпоха")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)

    figure.savefig(args.output, dpi=160)
    if args.tsv is not None:
        write_epochs(args.tsv, series)


if __name__ == "__main__":
    main()
