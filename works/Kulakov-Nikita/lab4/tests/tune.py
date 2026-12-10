"""Compare a small set of training parameters using validation MSE."""

import argparse
import subprocess
import tempfile
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=LAB / "build")
    parser.add_argument("--epochs", type=int, default=150)
    args = parser.parse_args()

    rows = []
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "model.ckpt"
        for batch in (16, 32, 64):
            for learning_rate in (0.03, 0.1, 0.2):
                command = [
                    str(args.build / "submission"),
                    "--mode",
                    "train",
                    "--input",
                    str(LAB / "data" / "train.txt"),
                    "--val",
                    str(LAB / "data" / "val.txt"),
                    "--output",
                    str(checkpoint),
                    "--batch",
                    str(batch),
                    "--epochs",
                    str(args.epochs),
                    "--lr",
                    str(learning_rate),
                    "--seed",
                    "2026",
                    "--log-every",
                    str(args.epochs),
                ]
                process = subprocess.run(command, capture_output=True, text=True, check=False)
                if process.returncode != 0:
                    raise RuntimeError(process.stderr.strip())
                final = next(
                    line for line in process.stdout.splitlines() if line.startswith("final ")
                )
                validation_mse = float(final.split("val_mse=")[1])
                rows.append((validation_mse, batch, learning_rate))
                print(f"batch={batch} lr={learning_rate:g} val_mse={validation_mse:.8g}")

    best = min(rows)
    print(f"best: batch={best[1]} lr={best[2]:g} val_mse={best[0]:.8g}")


if __name__ == "__main__":
    main()
