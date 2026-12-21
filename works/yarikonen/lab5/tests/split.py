from pathlib import Path

import numpy as np

root = Path("build/cifar-100-binary")
records = np.fromfile(root / "train.bin", dtype=np.uint8).reshape(50000, 3074)
order = np.random.default_rng(42).permutation(len(records))
for name, ids in [
    ("train", order[:45000]),
    ("val", order[45000:]),
    ("small", order[:32]),
    ("bench", order[:2048]),
]:
    records[ids].tofile(root / (name + "_split.bin"))
