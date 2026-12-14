import argparse
import hashlib
import json
import re
import unicodedata
import shutil
import gc
import pyarrow as pa


from pathlib import Path

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer
from tqdm import tqdm


def clean(text):
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text).strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--train_tokens", type=int, default=100_000_000)
    p.add_argument("--val_tokens", type=int, default=1_000_000)
    p.add_argument("--context", type=int, default=1024)
    p.add_argument("--zh_ratio", type=float, default=0.6)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)

    tok = Tokenizer.from_file(a.tokenizer)
    bos = tok.token_to_id("<bos>")
    eos = tok.token_to_id("<eos>")

    shutil.copyfile(a.tokenizer, out / "tokenizer.json")

    rng = np.random.default_rng(a.seed)
    seen = set()

    arrays = {}
    positions = {}
    targets = {}
    counts = {}

    # 预分配磁盘映射数组，并随机分配中英文样本位置
    for split, budget in [
        ("train", a.train_tokens),
        ("val", a.val_tokens)
    ]:
        n = budget // a.context
        n_zh = round(n * a.zh_ratio)

        order = rng.permutation(n)

        positions[split] = {
            "zh": order[:n_zh],
            "en": order[n_zh:]
        }

        targets[split] = {
            "zh": n_zh,
            "en": n - n_zh
        }

        counts[split] = {"zh": 0, "en": 0}

        arrays[split] = {}

        for suffix in ["x", "y"]:
            arrays[split][suffix] = np.lib.format.open_memmap(
                out / f"{split}_{suffix}.npy",
                mode="w+",
                dtype=np.int32,
                shape=(n, a.context)
            )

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
        )

        ds = ds.shuffle(
            seed=a.seed,
            buffer_size=1000
        )

        buffers = {"train": [], "val": []}

        progress = tqdm(
            total=sum(targets[s][lang] for s in targets)
                  * a.context,
            desc=f"{lang} tokens",
            unit="tok",
            unit_scale=True
        )

        for row in ds:

            if all(
                counts[s][lang] >= targets[s][lang]
                for s in targets
            ):
                break

            text = clean(row["text"])

            if not text:
                continue

            # 与原 prepare.py 使用相同的哈希规则
            digest = hashlib.sha256(
                json.dumps(
                    text,
                    ensure_ascii=False
                ).encode()
            ).hexdigest()

            split = "val" if int(digest, 16) % 100 == 0 else "train"

            if counts[split][lang] >= targets[split][lang]:
                continue

            if digest in seen:
                continue

            seen.add(digest)

            ids = [bos] + tok.encode(text).ids + [eos]
            buf = buffers[split]
            buf.extend(ids)

            offset = 0

            while (
                len(buf) - offset >= a.context + 1
                and counts[split][lang] < targets[split][lang]
            ):
                j = counts[split][lang]
                index = positions[split][lang][j]

                arrays[split]["x"][index] = \
                    buf[offset:offset + a.context]

                arrays[split]["y"][index] = \
                    buf[offset + 1:offset + a.context + 1]

                counts[split][lang] += 1
                offset += a.context

                progress.update(a.context)

            buffers[split] = buf[offset:]

        progress.close()
        del ds
        gc.collect()


        for split in targets:
            if counts[split][lang] != targets[split][lang]:
                raise RuntimeError(
                    f"Insufficient data: {lang}/{split}"
                )

    stats = {}

    for split in arrays:

        arrays[split]["x"].flush()
        arrays[split]["y"].flush()

        stats[split] = {
            lang: counts[split][lang] * a.context
            for lang in ["zh", "en"]
        }

        stats[split]["total_tokens"] = sum(
            stats[split].values()
        )

    meta = {
        "vocab_size": tok.get_vocab_size(),
        "context": a.context,
        "sft": False,
        "seed": a.seed,
        "sources": [s[1] for s in sources],
        "statistics": stats
    }

    (out / "meta.json").write_text(
        json.dumps(meta, indent=2)
    )

    print(json.dumps(meta, indent=2))
    print("Dataset preparation completed.")


if __name__ == "__main__":
    import os
    import sys

    main()

    sys.stdout.flush()
    sys.stderr.flush()

    os._exit(0)
