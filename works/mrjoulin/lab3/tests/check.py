"""End-to-end check of build/submission against a SciPy reference.

Writes test PNGs to a temporary folder, runs the program in all modes with
several block shapes and rows per thread, then compares the output pixels
with the reference.
Also checks the exit codes on bad arguments and unsupported inputs.

Usage: python tests/check.py [--binary build/submission] [--image data/itmo-mac.png]
"""

import argparse
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

TOLERANCE = 5  # max allowed difference inside the frame, from the task
MODES = ("global", "shared", "shuffle")
# (block, rows); None keeps the program default (32x8, 8 rows)
CONFIGS = (
    (None, None),
    ("32x8", "1"),
    ("32x8", "2"),
    ("32x8", "4"),
    ("16x16", "2"),
    ("32x32", "4"),
    ("7x5", "8"),
    ("7x5", "1"),
)
EXPECTED: dict[Path, np.ndarray] = {}  # reference output for every written test PNG
KX = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
KY = KX.T


def to_gray(pixels: np.ndarray) -> np.ndarray:
    if pixels.ndim == 2:
        return pixels
    rgb = pixels.astype(np.int64)
    gray = (299 * rgb[..., 0] + 587 * rgb[..., 1] + 114 * rgb[..., 2] + 500) // 1000
    return gray.astype(np.uint8)


def reference(gray: np.ndarray) -> np.ndarray:
    height, width = gray.shape
    result = np.zeros_like(gray)
    if height < 3 or width < 3:
        return result
    # correlate keeps the masks as written in the task (convolve would flip them)
    gx = ndimage.correlate(gray.astype(np.int64), KX, mode="constant")
    gy = ndimage.correlate(gray.astype(np.int64), KY, mode="constant")
    magnitude = np.floor(np.sqrt(gx * gx + gy * gy) + 0.5)
    result[1:-1, 1:-1] = np.minimum(magnitude, 255)[1:-1, 1:-1]
    return result


def test_images(photo: str) -> Iterator[tuple[str, np.ndarray]]:
    rng = np.random.default_rng(2026)
    yield "example from the task", np.array([[20, 23, 26], [24, 27, 30], [28, 31, 34]], np.uint8)
    yield "constant 77", np.full((48, 64), 77, np.uint8)
    vertical = np.zeros((29, 37), np.uint8)
    vertical[:, 18:] = 255
    yield "vertical step 0/255", vertical
    yield "horizontal step 0/255", np.ascontiguousarray(vertical.T)
    yield "ramp 2.5 per column", np.tile((np.arange(100) * 2.5).astype(np.uint8), (50, 1))
    for height, width in [(1, 1), (2, 2), (1, 7), (7, 1), (2, 9), (3, 4)]:
        yield "small random", rng.integers(0, 256, (height, width), dtype=np.uint8)
    for height, width in [(17, 33), (65, 129), (777, 1000)]:
        yield "random", rng.integers(0, 256, (height, width), dtype=np.uint8)
    yield "random RGB", rng.integers(0, 256, (131, 257, 3), dtype=np.uint8)
    yield "photo RGB", np.array(Image.open(photo))
    # Same photo converted here: the program and the reference share one gray input.
    yield "photo gray (NumPy)", to_gray(np.array(Image.open(photo)))


def run(binary: str, *args: object) -> int:
    return subprocess.run([binary, *map(str, args)], capture_output=True).returncode


def compare(output_path: Path, expected: np.ndarray) -> tuple[bool, int, int] | None:
    with Image.open(output_path) as image:
        if image.mode != "L":
            return None
        got = np.array(image).astype(np.int64)
    diff = np.abs(got - expected.astype(np.int64))
    frame = np.ones(expected.shape, bool)
    frame[1:-1, 1:-1] = False
    frame_ok = bool(np.all(got[frame] == 0))
    return frame_ok, int(diff.max()), int(np.count_nonzero(diff > TOLERANCE))


def run_case(binary: str, input_path: Path, mode: str, block: str | None, rows: str | None):
    """Runs one configuration; returns (frame_ok, max_err, bad) or None on failure."""
    output_path = input_path.with_name(f"{input_path.stem}_{mode}_{block}_{rows}.png")
    extra = (["--block", block] if block else []) + (["--rows", rows] if rows else [])
    code = run(binary, "--input", input_path, "--output", output_path, "--mode", mode, *extra)
    return compare(output_path, EXPECTED[input_path]) if code == 0 else None


def check_images(binary: str, photo: str, folder: Path) -> int:
    print(f"{'case':<22} {'size':>9} ch {'mode':<8} {'block':<5} rows max_err bad result")
    failures = 0
    for number, (name, pixels) in enumerate(test_images(photo)):
        input_path = folder / f"case{number}.png"
        Image.fromarray(pixels).save(input_path)
        EXPECTED[input_path] = reference(to_gray(pixels))
        size = f"{pixels.shape[1]}x{pixels.shape[0]}"
        channels = 1 if pixels.ndim == 2 else 3
        for mode in MODES:
            for block, rows in CONFIGS:
                # shuffle needs block.x % 32 == 0, shared a 32x8 block
                if mode == "shuffle" and block is not None and int(block.split("x")[0]) % 32 != 0:
                    continue
                if mode == "shared" and block not in (None, "32x8"):
                    continue
                stats = run_case(binary, input_path, mode, block, rows)
                ok = stats is not None and stats[0] and stats[1] <= TOLERANCE
                failures += not ok
                max_err, bad = (stats[1], stats[2]) if stats else ("-", "-")
                print(
                    f"{name:<22} {size:>9} {channels:>2} {mode:<8} {block or '32x8':<5} "
                    f"{rows or '8':>4} {max_err:>7} {bad:>3} {'ok' if ok else 'FAIL'}"
                )
    return failures


def save_bad_inputs(folder: Path) -> None:
    Image.new("RGBA", (4, 4)).save(folder / "rgba.png")
    Image.new("LA", (4, 4)).save(folder / "gray_alpha.png")
    Image.new("P", (4, 4)).save(folder / "palette.png")
    Image.new("L", (4, 4)).save(folder / "gray_trns.png", transparency=0)
    Image.fromarray(np.zeros((4, 4), np.uint16)).save(folder / "gray16.png")
    (folder / "text.png").write_text("not a png")
    Image.new("L", (4, 4)).save(folder / "ok.png")


def check_errors(binary: str, folder: Path) -> int:
    save_bad_inputs(folder)
    ok, out = folder / "ok.png", folder / "err_out.png"
    cases = [
        ("--help", ["--help"], 0),
        ("no arguments", [], 2),
        ("no --output", ["--input", ok], 2),
        ("missing input file", ["--input", folder / "nope.png", "--output", out], 2),
        ("unknown mode", ["--input", ok, "--output", out, "--mode", "fast"], 2),
        ("block 64x32", ["--input", ok, "--output", out, "--block", "64x32"], 2),
        (
            "shuffle with block 16x16",
            ["--input", ok, "--output", out, "--mode", "shuffle", "--block", "16x16"],
            2,
        ),
        (
            "shared with block 16x16",
            ["--input", ok, "--output", out, "--mode", "shared", "--block", "16x16"],
            2,
        ),
        ("rows 3", ["--input", ok, "--output", out, "--rows", "3"], 2),
        ("unknown flag", ["--input", ok, "--output", out, "--fast", "1"], 2),
        ("output is a folder", ["--input", ok, "--output", folder], 1),
    ]
    for name in ["rgba", "gray_alpha", "palette", "gray_trns", "gray16", "text"]:
        cases.append((f"{name}.png", ["--input", folder / f"{name}.png", "--output", out], 2))

    failures = 0
    print(f"\n{'error case':<24} expected got result")
    for name, args, expected in cases:
        code = run(binary, *args)
        failures += code != expected
        print(f"{name:<24} {expected:>8} {code:>3} {'ok' if code == expected else 'FAIL'}")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", default="build/submission")
    parser.add_argument("--image", default="data/itmo-mac.png")
    args = parser.parse_args()
    binary = str(Path(args.binary).resolve())

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        failures = check_images(binary, args.image, folder)
        failures += check_errors(binary, folder)
    print(f"\nfailures: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
