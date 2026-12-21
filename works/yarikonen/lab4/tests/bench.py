"""Compare per-step and per-epoch reads after tests/check.py."""

import statistics
import subprocess
from pathlib import Path

build = Path("build").resolve()
for batch in [32, 64, 256]:
    timings = {"step": [], "epoch": []}
    for repeat in range(5):
        modes = ["step", "epoch"] if repeat % 2 == 0 else ["epoch", "step"]
        for mode in modes:
            path = build / f"{mode}.ckpt"
            args = [
                build / "submission",
                "--mode",
                "train",
                "--input",
                build / "data/train.txt",
                "--output",
                path,
                "--epochs",
                "400",
                "--batch",
                str(batch),
            ]
            if mode == "step":
                args.append("--sync-loss")
            line = subprocess.check_output(args, text=True)
            timings[mode].append(float(line.split("us_per_step=")[1]))
        assert (build / "step.ckpt").read_bytes() == (build / "epoch.ckpt").read_bytes()
    for mode, times in timings.items():
        print(batch, mode, times, statistics.median(times), flush=True)
