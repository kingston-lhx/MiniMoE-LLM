import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
os.environ.setdefault("RAYON_NUM_THREADS", "12")

import json
import hashlib
import sqlite3
import shutil
import argparse
import sys

from pathlib import Path
from itertools import islice

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer
from tqdm import tqdm

from minimoe.data_pipeline.pretrain_utils import clean

SOURCES = [
    ("zh", "Skywork/SkyPile-150B", None),
    ("en", "HuggingFaceFW/fineweb-edu", "sample-10BT")
]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tokens_per_lang", type=int, default=5000000)
    p.add_argument("--context", type=int, default=1024)
    p.add_argument("--encode_batch", type=int, default=128)
    p.add_argument("--seed", type=int, default=2026)
    a = p.parse_args()

    base = Path(a.base)
    out = Path(a.out)

    out.mkdir(parents=True, exist_ok=False)

    meta = json.loads((base/"meta.json").read_text())

    tok = Tokenizer.from_file(str(base/"tokenizer.json"))

    bos = tok.token_to_id("<bos>")
    eos = tok.token_to_id("<eos>")

    shutil.copyfile(
        base/"tokenizer.json",
        out/"tokenizer.json"
    )

    train_db = sqlite3.connect(
        f"file:{(base/'dedup.sqlite').resolve()}?mode=ro",
        uri=True
    )

    test_seen = set()
    statistics = {}
    all_blocks = []

    target_rows = a.tokens_per_lang // a.context

    for lang, repo, config in SOURCES:

        ds = load_dataset(
            repo,
            name=config,
            revision=meta["sources"][lang],
            split="train",
            streaming=True
        ).shuffle(
            seed=a.seed,
            buffer_size=100
        )

        it = iter(ds)

        buffer = []
        blocks = []

        rejected_train = 0
        rejected_val = 0
        rejected_duplicate = 0
        accepted = 0

        bar = tqdm(
            total=target_rows*a.context,
            desc=lang,
            unit="tok",
            unit_scale=True
        )

        while len(blocks) < target_rows:

            rows = list(islice(it, a.encode_batch))

            if not rows:
                raise RuntimeError(f"Insufficient {lang} data")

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

                # 排除原验证集哈希分区
                if int.from_bytes(digest, "big") % 100 == 0:
                    rejected_val += 1
                    continue

                # 排除1B训练文档
                exists = train_db.execute(
                    "SELECT 1 FROM documents WHERE digest=?",
                    (digest,)
                ).fetchone()

                if exists:
                    rejected_train += 1
                    continue

                # 测试集内部去重
                if digest in test_seen:
                    rejected_duplicate += 1
                    continue

                test_seen.add(digest)
                texts.append(text)
                accepted += 1

            for enc in tok.encode_batch(texts):
                buffer.extend([bos])
                buffer.extend(enc.ids)
                buffer.extend([eos])

            take = min(
                max(0, (len(buffer)-1)//a.context),
                target_rows-len(blocks)
            )

            if take == 0:
                continue

            ids = np.asarray(
                buffer[:take*a.context+1],
                dtype=np.uint16
            )

            packed = np.lib.stride_tricks.sliding_window_view(
                ids, a.context+1
            )[::a.context]

            blocks.extend(packed[:take].copy())

            buffer = buffer[take*a.context:]

            bar.update(take*a.context)

        bar.close()

        array = np.stack(blocks)

        np.save(out/f"test_{lang}_tokens.npy", array)

        all_blocks.append(array)

        statistics[lang] = {
            "rows": len(array),
            "tokens": len(array)*a.context,
            "accepted_documents": accepted,
            "rejected_train_documents": rejected_train,
            "rejected_val_documents": rejected_val,
            "rejected_duplicates": rejected_duplicate
        }

        print(lang, statistics[lang], flush=True)

    combined = np.concatenate(all_blocks, axis=0)

    np.save(out/"test_tokens.npy", combined)

    result = {
        "vocab_size": tok.get_vocab_size(),
        "context": a.context,
        "storage": "uint16_packed",
        "seed": a.seed,
        "sources": meta["sources"],
        "statistics": statistics,
        "total_tokens": len(combined)*a.context
    }

    (out/"meta.json").write_text(
        json.dumps(result, indent=2)
    )

    # 持久化文档哈希，便于后续污染检查
    with open(out/"document_hashes.txt", "w") as f:
        for digest in sorted(test_seen):
            f.write(digest.hex()+"\n")

    train_db.close()

    print(json.dumps(result, indent=2))
    print("Independent test dataset completed.")

if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
