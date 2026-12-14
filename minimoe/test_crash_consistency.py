import json
import hashlib
import sqlite3
import numpy as np
from pathlib import Path

a = Path("data/processed/sharded_full_10m")
b = Path("data/processed/sharded_crash_10m")


def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)

    return h.hexdigest()


ma = json.loads((a/"meta.json").read_text())
mb = json.loads((b/"meta.json").read_text())

assert ma == mb, "Metadata mismatch"

manifest_a = json.loads((a/"manifest.json").read_text())
manifest_b = json.loads((b/"manifest.json").read_text())

assert manifest_a == manifest_b, "Manifest mismatch"

total_rows = 0

for shard in manifest_a:
    name = shard["file"]

    same = sha256(a/name) == sha256(b/name)

    print(name, "SHA256 identical:", same)

    assert same, f"Shard mismatch: {name}"

    arr = np.load(a/name, mmap_mode="r")

    assert arr.dtype == np.uint16
    assert arr.shape == (shard["rows"], 1025)
    assert arr.max() < ma["vocab_size"]
    assert not np.any(np.all(arr == 0, axis=1))

    total_rows += len(arr)

for name in ["tokenizer.json", "val_x.npy", "val_y.npy"]:
    assert sha256(a/name) == sha256(b/name)
    print(name, "SHA256 identical: True")

with sqlite3.connect(a/"dedup.sqlite") as db_a:
    with sqlite3.connect(b/"dedup.sqlite") as db_b:

        hashes_a = db_a.execute(
            "SELECT digest FROM documents ORDER BY digest"
        ).fetchall()

        hashes_b = db_b.execute(
            "SELECT digest FROM documents ORDER BY digest"
        ).fetchall()

        assert hashes_a == hashes_b

        print("Deduplication records identical: True")
        print("Unique documents:", len(hashes_a))

assert total_rows * 1024 == ma["statistics"]["train"]["total_tokens"]

print("Total rows:", total_rows)
print("Total tokens:", total_rows * 1024)
print("All consistency checks passed.")
