import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

folder = Path(sys.argv[1])
with (folder / "loss.csv").open() as f:
    rows = list(csv.DictReader(f))

ink = "#142f48"
plt.rcParams.update(
    {
        "font.size": 11,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.edgecolor": "#ccd6e2",
    }
)
ids = np.fromfile(folder / "order.bin", np.int32).reshape(12, -1)
label = "Без перемешивания" if (ids == np.arange(ids.shape[1])).all() else "Одинаковые батчи"
fig, axes = plt.subplots(1, 2, figsize=(12, 5.25))
fig.subplots_adjust(left=0.065, right=0.975, bottom=0.15, top=0.72, wspace=0.18)
fig.text(0.065, 0.89, "CIFAR-100   /   Ошибка после каждой эпохи", weight="bold", size=19)
fig.text(
    0.065,
    0.817,
    f"{label}   ·   64 изображения   ·   Adam, lr = 0,001   ·   Seed 42",
    size=11,
)
for ax, part, title in zip(
    axes, ["train", "val"], ["Обучение · 45 000 изображений", "Валидация · 5 000 изображений"]
):
    ax.set_title(title, loc="left", weight="bold", pad=10, fontsize=13, color=ink)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce4ec")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Cross-entropy")
    for model, color, style in [("CUDA", "#155ec3", "o-"), ("PyTorch", "#c44c12", "s--")]:
        values = [float(r[part + "_loss"]) for r in rows if r["model"] == model]
        assert len(values) == 12
        ax.plot(
            range(1, 13),
            values,
            style,
            lw=2,
            ms=5,
            color=color,
            mfc="white" if model == "PyTorch" else color,
            label=model,
        )
        if part == "val":
            i = values.index(min(values))
            ax.scatter(i + 1, values[i], s=110, facecolor="none", edgecolor=color)
    ax.set_ylim((1, 3.6) if part == "train" else (2.5, 3.6))
fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="upper right",
    bbox_to_anchor=(0.98, 0.97),
    ncol=2,
    frameon=False,
)
fig.savefig(folder / "loss.png", dpi=140)
fig.savefig(folder / "loss.pdf")
