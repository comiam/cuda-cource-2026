import argparse
import subprocess
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import cv2
import numpy as np

BENCH_MODES = ("global", "shared", "shared1x8")


def reference(image):
    if image.ndim == 3:
        b, g, r = cv2.split(image.astype(np.int32))
        image = ((299 * r + 587 * g + 114 * b + 500) // 1000).astype(np.uint8)
    gx = cv2.Sobel(image, cv2.CV_64F, 1, 0)
    gy = cv2.Sobel(image, cv2.CV_64F, 0, 1)
    edges = np.minimum(np.floor(np.hypot(gx, gy) + 0.5), 255).astype(np.uint8)
    edges[[0, -1], :] = 0
    edges[:, [0, -1]] = 0
    return edges


def run(exe, folder, mode, block, repeat):
    cmd = [
        exe,
        "--input",
        folder / "in.png",
        "--output",
        folder / "out.png",
        "--mode",
        mode,
        "--block-x",
        str(block[0]),
        "--block-y",
        str(block[1]),
        "--repeat",
        str(repeat),
    ]
    output = subprocess.check_output(cmd, text=True)
    return {k: float(v) for k, v in (pair.split("=") for pair in output.split())}


def check(exe, folder, photo):
    rng = np.random.default_rng(42)
    cases = {
        "constant": np.full((31, 35), 80, np.uint8),
        "step": np.full((17, 33), 255, np.uint8),
        "1x1": np.array([[7]], np.uint8),
        "2x9": np.arange(18, dtype=np.uint8).reshape(9, 2),
        "9x2": np.arange(18, dtype=np.uint8).reshape(2, 9),
        "gradient": np.array([[20, 23, 26], [24, 27, 30], [28, 31, 34]], np.uint8),
        "rgb": rng.integers(0, 256, (37, 65, 3), dtype=np.uint8),
        "tail": rng.integers(0, 64, (131, 133), dtype=np.uint8),
        "tile": rng.integers(0, 256, (64, 30), dtype=np.uint8),
        "one_extra": rng.integers(0, 256, (65, 31), dtype=np.uint8),
        "seams": rng.integers(0, 256, (130, 62), dtype=np.uint8),
        "photo": photo,
        "cat": cv2.imread("data/cat.png"),
    }
    cases["step"][:, :16] = 0
    for name, image in cases.items():
        expected = reference(image)
        if name == "gradient":
            assert expected[1, 1] == 40
        cv2.imwrite(str(folder / "in.png"), image)
        for mode in BENCH_MODES + ("shared1x8_strip",):
            block = (32, 8) if name in ("tile", "one_extra", "seams", "cat") else (16, 16)
            run(exe, folder, mode, block, 1)
            actual = cv2.imread(str(folder / "out.png"), cv2.IMREAD_UNCHANGED)
            assert actual.shape == expected.shape and actual.dtype == np.uint8
            diff = cv2.absdiff(actual, expected)
            print(name, mode, "max_error", diff.max(), "mismatches", np.count_nonzero(diff))
            assert not diff.any()


def bench(exe, folder, photo):
    print("width height mode block min_ms median_ms max_ms")
    for w, h in [(640, 480), (1920, 1080), (3840, 2160)]:
        image = cv2.resize(photo, (w, h))
        cv2.imwrite(str(folder / "in.png"), image)
        expected = reference(image)
        for block in [(16, 16), (32, 8), (32, 16)]:
            times = {mode: [] for mode in BENCH_MODES}
            for i in range(len(BENCH_MODES)):
                for mode in BENCH_MODES[i:] + BENCH_MODES[:i]:
                    result = run(exe, folder, mode, block, 500)
                    times[mode].append(result["kernel_ms"])
                    if i == 0:
                        actual = cv2.imread(str(folder / "out.png"), cv2.IMREAD_UNCHANGED)
                        np.testing.assert_array_equal(actual, expected)
            for mode, values in times.items():
                print(w, h, mode, block, min(values), median(values), max(values), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", type=Path, default=Path("build/submission"))
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    photo = cv2.imread("data/sample.png")
    with TemporaryDirectory() as tmp:
        if args.bench:
            bench(args.exe, Path(tmp), photo)
        else:
            check(args.exe, Path(tmp), photo)


if __name__ == "__main__":
    main()
