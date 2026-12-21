from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

INPUT = Path("data")
OUTPUT = Path("data/test")
OUTPUT.mkdir(exist_ok=True)
cases = []

rng = np.random.default_rng(42)


def load_image(path):
    img = np.array(Image.open(path))

    if img.dtype != np.uint8:
        raise ValueError(f"Expected 8-bit image: {path}")

    if img.ndim == 2:
        return img

    if img.ndim == 3 and img.shape[2] == 3:
        img = img.astype(np.int32)

        r = img[:, :, 0]
        g = img[:, :, 1]
        b = img[:, :, 2]

        return ((299 * r + 587 * g + 114 * b + 500) // 1000).astype(np.uint8)

    raise ValueError(f"Unsupported image format: {path}")


def generate_reference(img):
    height, width = img.shape

    if width < 3 or height < 3:
        return np.zeros_like(img)

    img = img.astype(np.float64)

    gx = ndimage.sobel(img, axis=1, mode="constant")
    gy = ndimage.sobel(img, axis=0, mode="constant")

    result = np.sqrt(gx**2 + gy**2)
    result = np.clip(np.floor(result + 0.5), 0, 255)
    result = result.astype(np.uint8)

    result[0, :] = 0
    result[-1, :] = 0
    result[:, 0] = 0
    result[:, -1] = 0

    return result


def save_case(name, img):
    reference = generate_reference(img)

    img.tofile(OUTPUT / f"{name}_input.bin")
    reference.tofile(OUTPUT / f"{name}_reference.bin")

    height, width = img.shape

    cases.append(f"{name} {width} {height}")


# Existing images
for name in ["lab1", "cat", "constant"]:
    save_case(name, load_image(INPUT / f"{name}.png"))


# Gradient
gradient = np.tile(np.arange(256, dtype=np.uint8), (256, 1))

save_case("gradient", gradient)


# Large random image
save_case("random_large", rng.integers(0, 256, (2048, 2048), dtype=np.uint8))


# Random image with incomplete blocks
save_case("random_unaligned", rng.integers(0, 256, (2049, 1023), dtype=np.uint8))

(OUTPUT / "cases.txt").write_text("\n".join(cases) + "\n")
