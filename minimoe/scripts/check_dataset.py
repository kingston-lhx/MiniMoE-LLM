import sys
import json
import numpy as np
from pathlib import Path

p = Path(sys.argv[1])
meta = json.loads((p / "meta.json").read_text())

for split in ["train", "val"]:
    x = np.load(p / f"{split}_x.npy", mmap_mode="r")
    y = np.load(p / f"{split}_y.npy", mmap_mode="r")

    assert x.shape == y.shape
    assert x.shape[1] == meta["context"]
    assert x.size == meta["statistics"][split]["total_tokens"]
    assert x.dtype == y.dtype == np.int32

    for i in range(0, len(x), 1024):
        a = x[i:i+1024]
        b = y[i:i+1024]

        assert a.min() >= 0
        assert b.min() >= 0
        assert a.max() < meta["vocab_size"]
        assert b.max() < meta["vocab_size"]
        assert np.array_equal(a[:, 1:], b[:, :-1])
        assert not np.any(np.all(a == 0, axis=1))

    print(split, x.shape, x.size, "PASS")

print("All data integrity checks passed.")
