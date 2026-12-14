import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
os.environ.setdefault("RAYON_NUM_THREADS", "12")

import argparse
import hashlib
import json
import pickle
import shutil
import sys
import time

from pathlib import Path
from itertools import islice

import datasets
import numpy as np
from datasets import load_dataset
from huggingface_hub import HfApi
from tokenizers import Tokenizer
from tqdm import tqdm

from minimoe.data_pipeline.pretrain_utils import clean
from minimoe.data_pipeline.dedup import DedupStore


SOURCES = [
    ("zh", "Skywork/SkyPile-150B", None),
    ("en", "HuggingFaceFW/fineweb-edu", "sample-10BT")
]


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")

    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())

    os.replace(tmp, path)
    sync_dir(path.parent)


def atomic_array(path, array):
    tmp = path.with_suffix(".tmp")

    with open(tmp, "wb") as f:
        np.save(f, array)
        f.flush()
        os.fsync(f.fileno())

    os.replace(tmp, path)
    sync_dir(path.parent)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--train_tokens", type=int, default=1_000_000_000)
    p.add_argument("--context", type=int, default=1024)
    p.add_argument("--zh_ratio", type=float, default=0.6)
    p.add_argument("--encode_batch", type=int, default=128)
    p.add_argument("--shard_rows", type=int, default=8192)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop_after_shards", type=int, default=0)
    a = p.parse_args()

    out = Path(a.out)
    base = Path(a.base)

    assert a.context > 0
    assert a.shard_rows > 0
    assert a.encode_batch > 0
    assert 0 <= a.zh_ratio <= 1

    n = a.train_tokens // a.context
    n_zh = round(n * a.zh_ratio)

    targets = {
        "zh": n_zh,
        "en": n - n_zh
    }

    config = {
        "context": a.context,
        "targets": targets,
        "encode_batch": a.encode_batch,
        "shard_rows": a.shard_rows,
        "datasets_version": datasets.__version__,
        "base": str(base.resolve()),
        "tokenizer_sha256": hashlib.sha256(
            (base/"tokenizer.json").read_bytes()
        ).hexdigest()
    }

    if not a.resume:
        out.mkdir(parents=True, exist_ok=False)
        (out/"shards").mkdir()

        revisions = {
            lang: HfApi().dataset_info(repo).sha
            for lang, repo, _ in SOURCES
        }

        for name in [
            "tokenizer.json", "val_x.npy", "val_y.npy"
        ]:
            shutil.copyfile(base/name, out/name)

        config["revisions"] = revisions

        atomic_json(out/"build_config.json", config)

    else:
        saved = json.loads(
            (out/"build_config.json").read_text()
        )

        for key in config:
            if saved[key] != config[key]:
                raise ValueError(
                    f"Resume config mismatch: {key}"
                )

        config = saved

    tok = Tokenizer.from_file(
        str(out/"tokenizer.json")
    )

    assert tok.get_vocab_size() <= 65536

    bos = tok.token_to_id("<bos>")
    eos = tok.token_to_id("<eos>")

    db = DedupStore(out/"dedup.sqlite")
    conn = db.conn

    conn.execute("""
        CREATE TABLE IF NOT EXISTS progress (
            lang TEXT PRIMARY KEY,
            state BLOB NOT NULL
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS shards (
            name TEXT PRIMARY KEY,
            lang TEXT NOT NULL,
            rows INTEGER NOT NULL
        )
    """)

    conn.commit()

    committed_this_run = 0

    for lang, repo, name in SOURCES:

        row = conn.execute(
            "SELECT state FROM progress WHERE lang=?",
            (lang,)
        ).fetchone()

        state = pickle.loads(row[0]) if row else {
            "rows": 0,
            "index": 0,
            "buffer": [],
            "stream": None
        }

        count = state["rows"]
        index = state["index"]
        buffer = state["buffer"]

        if count >= targets[lang]:
            continue

        ds = load_dataset(
            repo,
            name=name,
            revision=config["revisions"][lang],
            split="train",
            streaming=True
        )

        if state["stream"] is not None:
            ds.load_state_dict(state["stream"])

        iterator = iter(ds)

        bar = tqdm(
            total=targets[lang] * a.context,
            initial=count * a.context,
            desc=lang,
            unit="tok",
            unit_scale=True
        )

        while count < targets[lang]:

            take = min(
                a.shard_rows,
                targets[lang] - count
            )

            required = take * a.context + 1

            try:
                conn.execute("BEGIN")

                while len(buffer) < required:

                    rows = list(
                        islice(iterator, a.encode_batch)
                    )

                    if not rows:
                        raise RuntimeError(
                            f"Insufficient source data: {lang}"
                        )

                    texts = []

                    for row in rows:
                        text = clean(row["text"])

                        if not text:
                            continue

                        digest = hashlib.sha256(
                            json.dumps(
                                text,
                                ensure_ascii=False
                            ).encode()
                        ).digest()

                        # 保留原验证集划分规则
                        if int.from_bytes(
                            digest, "big"
                        ) % 100 == 0:
                            continue

                        if db.add(digest):
                            texts.append(text)

                    for encoding in tok.encode_batch(texts):
                        buffer.extend([bos])
                        buffer.extend(encoding.ids)
                        buffer.extend([eos])

                ids = np.asarray(
                    buffer[:required],
                    dtype=np.uint16
                )

                blocks = np.lib.stride_tricks.sliding_window_view(
                    ids, a.context + 1
                )[::a.context]

                blocks = np.ascontiguousarray(
                    blocks[:take]
                )

                assert blocks.shape == (
                    take, a.context + 1
                )

                filename = f"{lang}_{index:06d}.npy"

                # 首先持久化分片文件
                atomic_array(
                    out/"shards"/filename,
                    blocks
                )

                # Fault injection: crash before transaction commit
                if os.environ.get("FAULT_INJECT_SHARD") == filename:
                    import signal
                    print(
                        f"Injecting crash after writing {filename}",
                        flush=True
                    )
                    os.kill(os.getpid(), signal.SIGKILL)

                remaining = buffer[take*a.context:]

                new_state = {
                    "rows": count + take,
                    "index": index + 1,
                    "buffer": remaining,
                    "stream": ds.state_dict()
                }

                # 同一事务内提交去重记录、游标及分片索引
                conn.execute(
                    "INSERT INTO shards VALUES (?, ?, ?)",
                    (filename, lang, take)
                )

                conn.execute(
                    "INSERT OR REPLACE INTO progress VALUES (?, ?)",
                    (lang, pickle.dumps(new_state))
                )

                conn.commit()

            except BaseException:
                conn.rollback()
                raise

            count += take
            index += 1
            buffer = remaining

            bar.update(take * a.context)

            committed_this_run += 1

            print(
                f"Committed {filename}: "
                f"{count}/{targets[lang]} rows",
                flush=True
            )

            if (
                a.stop_after_shards > 0
                and committed_this_run >= a.stop_after_shards
            ):
                bar.close()
                db.close()

                print("Intentional stop. Resume is available.")
                return

        bar.close()

    manifest = [
        {
            "file": f"shards/{name}",
            "lang": lang,
            "rows": rows
        }
        for name, lang, rows in conn.execute(
            "SELECT name, lang, rows FROM shards ORDER BY name"
        )
    ]

    assert sum(s["rows"] for s in manifest) == n

    for s in manifest:
        arr = np.load(
            out/s["file"],
            mmap_mode="r"
        )

        assert arr.shape == (
            s["rows"], a.context + 1
        )
        assert arr.dtype == np.uint16

    atomic_json(out/"manifest.json", manifest)

    meta = {
        "vocab_size": tok.get_vocab_size(),
        "context": a.context,
        "sft": False,
        "storage": "uint16_sharded",
        "sources": config["revisions"],
        "unique_documents": db.count(),
        "statistics": {
            "train": {
                "zh": targets["zh"] * a.context,
                "en": targets["en"] * a.context,
                "total_tokens": n * a.context
            },
            "val": {
                "total_tokens": int(
                    np.load(
                        out/"val_x.npy",
                        mmap_mode="r"
                    ).size
                )
            }
        }
    }

    atomic_json(out/"meta.json", meta)
    db.close()

    print(json.dumps(meta, indent=2))
    print("Dataset preparation completed.")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
