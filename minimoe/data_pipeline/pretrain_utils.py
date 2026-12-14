import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
os.environ.setdefault("RAYON_NUM_THREADS", "12")

import argparse
import hashlib
import json
import re
import shutil
import unicodedata
import sys
import time

from pathlib import Path
from itertools import islice

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer
from tqdm import tqdm


def clean(text):
    return re.sub(
        r"\s+", " ",
        unicodedata.normalize("NFKC", text)
    ).strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--train_tokens", type=int, default=1_000_000_000)
    p.add_argument("--context", type=int, default=1024)
    p.add_argument("--zh_ratio", type=float, default=0.6)
    p.add_argument("--encode_batch", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    start = time.perf_counter()

    out = Path(a.out)
    base = Path(a.base)

    tok = Tokenizer.from_file(
        str(base / "tokenizer.json")
    )

    assert tok.get_vocab_size() <= 65536

    out.mkdir(parents=True, exist_ok=False)

    bos = tok.token_to_id("<bos>")
    eos = tok.token_to_id("<eos>")

    # 复用固定 Tokenizer 和验证集
    for name in [
        "tokenizer.json",
        "val_x.npy",
        "val_y.npy"
    ]:
        shutil.copyfile(base / name, out / name)

    n = a.train_tokens // a.context
    n_zh = round(n * a.zh_ratio)

    targets = {
        "zh": n_zh,
        "en": n - n_zh
    }

    counts = {"zh": 0, "en": 0}

    rng = np.random.default_rng(a.seed)
    order = rng.permutation(n)

    positions = {
        "zh": order[:n_zh],
        "en": order[n_zh:]
    }

    packed = np.lib.format.open_memmap(
        out / "train_tokens.npy",
        mode="w+",
        dtype=np.uint16,
        shape=(n, a.context + 1)
    )

    seen = set()

    sources = [
        ("zh", "Skywork/SkyPile-150B", None),
        ("en", "HuggingFaceFW/fineweb-edu", "sample-10BT")
    ]

    for lang, repo, config in sources:

        print(f"\nProcessing {lang}: {repo}", flush=True)

        ds = load_dataset(
            repo,
            name=config,
            split="train",
            streaming=True
        ).shuffle(
            seed=a.seed,
            buffer_size=100
        )

        iterator = iter(ds)
        buffer = []

        progress = tqdm(
            total=targets[lang] * a.context,
            desc=lang,
            unit="tok",
            unit_scale=True
        )

        while counts[lang] < targets[lang]:

            rows = list(islice(iterator, a.encode_batch))

            if not rows:
                break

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

                # 保持原验证集哈希划分规则
                if int.from_bytes(digest, "big") % 100 == 0:
                    continue

                if digest in seen:
                    continue

                seen.add(digest)
                texts.append(text)

            if not texts:
                continue

            encodings = tok.encode_batch(texts)

            for encoding in encodings:
                buffer.extend([bos])
                buffer.extend(encoding.ids)
                buffer.extend([eos])

            available = (len(buffer) - 1) // a.context

            take = min(
                max(available, 0),
                targets[lang] - counts[lang]
            )

            if take == 0:
                continue

            ids = np.asarray(
                buffer[:take * a.context + 1],
                dtype=np.uint16
            )

            blocks = np.lib.stride_tricks.sliding_window_view(
                ids, a.context + 1
            )[::a.context]

            begin = counts[lang]
            end = begin + take

            packed[positions[lang][begin:end]] = blocks[:take]

            buffer = buffer[take * a.context:]
            counts[lang] = end

            progress.update(take * a.context)

        progress.close()

        if counts[lang] != targets[lang]:
            raise RuntimeError(
                f"Insufficient data for {lang}"
            )

        packed.flush()

        del iterator
        del ds

    packed.flush()

    meta = {
        "vocab_size": tok.get_vocab_size(),
        "context": a.context,
        "sft": False,
        "storage": "uint16_packed",
        "seed": a.seed,
        "statistics": {
            "train": {
                "zh": counts["zh"] * a.context,
                "en": counts["en"] * a.context,
                "total_tokens": n * a.context
            },
            "val": {
                "total_tokens": int(
                    np.load(
                        out / "val_x.npy",
                        mmap_mode="r"
                    ).size
                )
            }
        },
        "elapsed_seconds": time.perf_counter() - start
    }

    (out / "meta.json").write_text(
        json.dumps(meta, indent=2)
    )

    print(json.dumps(meta, indent=2))
    print("Dataset preparation completed.")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
