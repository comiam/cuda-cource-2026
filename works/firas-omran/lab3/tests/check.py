import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import correlate

ROOT = Path(__file__).resolve().parents[1]
GX = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
GY = GX.T


def gray(pixels):
    if pixels.ndim == 2:
        return pixels.astype(np.int32)
    return (pixels.astype(np.int32) @ [299, 587, 114] + 500) // 1000


def reference(pixels):
    y = gray(pixels)
    result = np.zeros(y.shape, dtype=np.uint8)
    if min(y.shape) >= 3:
        gx = correlate(y, GX, mode="constant")
        gy = correlate(y, GY, mode="constant")
        magnitude = np.floor(np.hypot(gx, gy) + 0.5).clip(0, 255)
        result[1:-1, 1:-1] = magnitude[1:-1, 1:-1]
    return result


def compare(binary, source, destination, mode, expected):
    command = [binary, "--input", source, "--output", destination]
    if mode != "default":
        command.extend(["--mode", mode])
    subprocess.run(command, check=True)
    with Image.open(destination) as image:
        if image.format != "PNG" or image.mode != "L" or "transparency" in image.info:
            raise AssertionError("Expected an opaque 8-bit grayscale PNG")
        actual = np.asarray(image).astype(np.int32)
    if actual.shape != expected.shape:
        raise AssertionError(f"Wrong size: {actual.shape}, expected {expected.shape}")
    error = np.abs(actual - expected)
    max_error = int(error.max())
    mismatches = int(np.count_nonzero(error))
    print(f"| {source.stem} | {mode} | {max_error} | {mismatches} |", flush=True)
    if mismatches:
        raise AssertionError(f"{source.stem}, {mode}: {mismatches} unequal pixels")


def check_cases(binary, directory):
    gradient = np.array([[20, 23, 26], [24, 27, 30], [28, 31, 34]], dtype=np.uint8)
    expected_gradient = np.zeros((3, 3), dtype=np.uint8)
    expected_gradient[1, 1] = 40
    np.testing.assert_array_equal(reference(gradient), expected_gradient)

    step = np.zeros((31, 35), dtype=np.uint8)
    step[:, 17:] = 255
    rng = np.random.default_rng(2026)
    cases = {
        "constant": np.full((19, 23), 87, dtype=np.uint8),
        "gradient-3x3": gradient,
        "vertical-edge": step,
        "small-1x1": np.full((1, 1), 255, dtype=np.uint8),
        "small-2x17": np.full((17, 2, 3), 255, dtype=np.uint8),
        "small-19x2": np.full((2, 19), 125, dtype=np.uint8),
        "rgb-33x17": rng.integers(0, 256, (17, 33, 3), dtype=np.uint8),
    }
    sources = []
    for name, pixels in cases.items():
        path = directory / f"{name}.png"
        Image.fromarray(pixels).save(path)
        sources.append((path, pixels))
    photo = ROOT / "data/astronaut.png"
    with Image.open(photo) as image:
        sources.append((photo, np.asarray(image)))
    print("| Вход | Режим | Макс. ошибка | Несовпавшие пиксели |")
    print("| --- | --- | --- | --- |")
    for path, pixels in sources:
        expected = reference(pixels)
        for mode in ("global", "shared"):
            compare(binary, path, directory / "result.png", mode, expected)
    compare(binary, sources[1][0], directory / "result.png", "default", expected_gradient)


def expect_exit(code, command):
    status = subprocess.run(command, capture_output=True).returncode
    if status != code:
        raise AssertionError(f"Expected exit {code}, got {status}: {command}")


def check_cli(binary, directory):
    output = directory / "invalid-output.png"
    source = directory / "constant.png"
    valid = [binary, "--input", source, "--output", output]
    expect_exit(0, [binary, "--help"])
    expect_exit(2, [binary])
    expect_exit(2, valid + ["--mode", "invalid"])
    expect_exit(2, [binary, "--input", directory / "missing.png", "--output", output])
    expect_exit(1, [binary, "--input", source, "--output", directory])
    transparent = directory / "transparent.png"
    Image.new("RGB", (4, 4)).save(transparent, transparency=(0, 0, 0))
    rgba = directory / "rgba.png"
    Image.new("RGBA", (4, 4)).save(rgba)
    sixteen = directory / "16-bit.png"
    Image.fromarray(np.full((4, 4), 511, dtype=np.uint16)).save(sixteen)
    for path in (transparent, rgba, sixteen):
        expect_exit(2, [binary, "--input", path, "--output", output])
    print("CLI: help, invalid mode/input, PNG formats and write error passed.")


if __name__ == "__main__":
    executable = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "build/submission"
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        check_cases(executable, directory)
        check_cli(executable, directory)
