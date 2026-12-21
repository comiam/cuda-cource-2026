import re
import subprocess
from pathlib import Path
from statistics import median

build = Path("build").resolve()
for size in [32, 64, 128]:
    times = {"cpu": [], "gpu": []}
    for repeat in range(3):
        for mode in ["cpu", "gpu"] if repeat % 2 == 0 else ["gpu", "cpu"]:
            args = [
                build / "submission",
                "--mode",
                "train",
                "--input",
                build / "cifar-100-binary/bench_split.bin",
                "--output",
                build / f"{mode}.ckpt",
                "--batch",
                str(size),
                "--epochs",
                "12",
            ]
            if mode == "cpu":
                args.append("--cpu-input")
            log = subprocess.check_output(args, text=True)
            epochs = list(map(float, re.findall(r"seconds=(\S+)", log)))[2:]
            times[mode].append(sum(epochs) * 1e6 * size / (2048 * len(epochs)))
    for mode, values in times.items():
        print(size, mode, values, median(values), flush=True)
