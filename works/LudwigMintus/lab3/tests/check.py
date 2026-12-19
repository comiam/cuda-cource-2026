import argparse
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import correlate

LAB = Path(__file__).resolve().parents[1]
MODES = ("global", "shared", "shared-linear", "window")
GX = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
GY = GX.T


def reference(image):
    pixels = np.asarray(image).astype(np.int32)
    if pixels.ndim == 3:
        pixels = (pixels @ [299, 587, 114] + 500) // 1000
    gx, gy = correlate(pixels, GX, mode="constant"), correlate(pixels, GY, mode="constant")
    edges = np.minimum(np.floor(np.hypot(gx, gy) + 0.5), 255).astype(np.uint8)
    edges[[0, -1], :] = 0
    edges[:, [0, -1]] = 0
    return edges


def check_image(binary, path, output):
    with Image.open(path) as image:
        expected = reference(image)
    timing = {}
    for mode in MODES:
        run = subprocess.run(
            [binary, "--input", path, "--output", output, "--mode", mode],
            check=True,
            capture_output=True,
            text=True,
        )
        with Image.open(output) as image:
            assert image.mode == "L" and "transparency" not in image.info
            pixels = np.asarray(image).astype(np.int16)
        np.testing.assert_equal(pixels.shape, expected.shape)
        np.testing.assert_array_equal(pixels[[0, -1], :], 0)
        np.testing.assert_array_equal(pixels[:, [0, -1]], 0)
        error = np.abs(pixels - expected)
        assert error.max() <= 5, (path, mode, error.max())
        timing[mode] = float(re.search(r"filter_ms=([^ ]+)", run.stdout)[1])
        print(f"{path.stem} {mode}: max={error.max()} differing={np.count_nonzero(error)}")
    return timing


def main():
    parser = argparse.ArgumentParser(description="Check Sobel or compare GPU filter times")
    parser.add_argument("binary", type=Path, nargs="?", default=LAB / "build/submission")
    parser.add_argument("--bench", action="store_true", help="compare modes on three resolutions")
    args = parser.parse_args()
    binary = args.binary.resolve()
    photo = LAB / "data/astronaut.png"
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        output = work / "output.png"
        if args.bench:
            with Image.open(photo) as image:
                for width, height in ((513, 319), (1921, 1081), (4097, 2161)):
                    path = work / f"{width}x{height}.png"
                    image.resize((width, height)).save(path)
                    times = check_image(binary, path, output)
                    fastest = min(times, key=times.get)
                    print(f"{path.stem}: {times}, fastest={fastest}")
                    if times["shared"] > 0:
                        print(f"global / shared = {times['global'] / times['shared']:.3f}x")
            return

        rng = np.random.default_rng(42)
        gradient = np.array([[20, 23, 26], [24, 27, 30], [28, 31, 34]], dtype=np.uint8)
        np.testing.assert_equal(reference(Image.fromarray(gradient))[1, 1], 40)
        cases = {
            "constant": np.full((19, 47), 123, dtype=np.uint8),
            "gradient": gradient,
            "two-columns": rng.integers(0, 256, (21, 2), dtype=np.uint8),
            "one-row": rng.integers(0, 256, (1, 73), dtype=np.uint8),
            "partial-rgb": rng.integers(0, 256, (19, 131, 3), dtype=np.uint8),
            # Низкий контраст сохраняет разницу градиентов на границах тайлов.
            "exact-tile": rng.integers(0, 32, (16, 120), dtype=np.uint8),
            "tile-seams": rng.integers(0, 32, (35, 243), dtype=np.uint8),
        }
        for name, pixels in cases.items():
            path = work / f"{name}.png"
            Image.fromarray(pixels).save(path)
            check_image(binary, path, output)
        check_image(binary, photo, output)
        bad = work / "transparent.png"
        Image.new("RGBA", (3, 3)).save(bad)
        result = subprocess.run([binary, "--input", bad, "--output", output], capture_output=True)
        np.testing.assert_equal(result.returncode, 2)


if __name__ == "__main__":
    main()
