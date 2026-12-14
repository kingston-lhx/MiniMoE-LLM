import os
import json
import random
import hashlib
import argparse
import unicodedata

from pathlib import Path
from collections import Counter
from datasets import load_dataset
from huggingface_hub import HfApi
from tokenizers import Tokenizer
from tqdm import tqdm

ZH_REPO = "m-a-p/COIG-CQIA"
EN_REPO = "HuggingFaceH4/ultrachat_200k"

ZH_QUOTAS = {
    "chinese_traditional": 2000,
    "coig_pc": 3000,
    "wiki": 5000,
    "wikihow": 5000,
    "zhihu": 5000,
    "douban": 3000,
    "segmentfault": 3000,
    "xhs": 4000
}

SPECIAL = [
    "<bos>", "<eos>", "<pad>",
    "<unk>", "<user>", "<assistant>"
]


def clean(text):
    if not isinstance(text, str):
        return ""

    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    text = text.replace("\x00", "")

    return text.strip()


def normalize_messages(messages):
    if not isinstance(messages, list):
        return None

    result = []

    for m in messages:
        role = m.get("role")
        content = clean(m.get("content"))

        if role not in ("user", "assistant"):
            return None

        if not content:
            return None

        if any(s in content for s in SPECIAL):
            return None

        result.append({
            "role": role,
            "content": content
        })

    if len(result) < 2:
        return None

    if len(result) % 2 != 0:
        return None

    for i, m in enumerate(result):
        expected = "user" if i % 2 == 0 else "assistant"

        if m["role"] != expected:
            return None

    return result


def digest(text):
    return hashlib.sha256(
        text.encode("utf8")
    ).hexdigest()


def main():
    p = argparse.ArgumentParser()

    p.add_argument("--out", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--context", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--scale", type=float, default=1.0)

    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)

    tok = Tokenizer.from_file(a.tokenizer)

    revisions = {
        ZH_REPO: HfApi().dataset_info(ZH_REPO).sha,
        EN_REPO: HfApi().dataset_info(EN_REPO).sha
    }

    rng = random.Random(a.seed)

    seen_prompt = set()
    seen_dialogue = set()

    records = {
        "train": [],
        "val": [],
        "test": []
    }

    rejected = Counter()

    def accept(messages, lang, source, split=None):

        messages = normalize_messages(messages)

        if messages is None:
            rejected["invalid_messages"] += 1
            return None

        texts = [m["content"] for m in messages]

        encodings = tok.encode_batch(
            texts,
            add_special_tokens=False
        )

        total = 1
        assistant_tokens = 0

        for m, enc in zip(messages, encodings):
            length = len(enc.ids)
            total += length + 1

            if m["role"] == "assistant":
                total += 1
                assistant_tokens += length + 1

        if total > a.context + 1:
            rejected["too_long"] += 1
            return None

        if assistant_tokens < 8:
            rejected["too_short_answer"] += 1
            return None

        ph = digest(messages[0]["content"])

        dh = digest(json.dumps(
            messages,
            ensure_ascii=False,
            sort_keys=True
        ))

        if ph in seen_prompt or dh in seen_dialogue:
            rejected["duplicate"] += 1
            return None

        seen_prompt.add(ph)
        seen_dialogue.add(dh)

        if split is None:
            bucket = int(ph, 16) % 100

            if bucket < 2:
                split = "test"
            elif bucket < 4:
                split = "val"
            else:
                split = "train"

        records[split].append({
            "language": lang,
            "source": source,
            "messages": messages,
            "prompt_hash": ph,
            "dialogue_hash": dh,
            "sequence_tokens": total,
            "assistant_tokens": assistant_tokens
        })

        return split

    # 中文指令数据
    for config, quota in ZH_QUOTAS.items():

        target = max(1, round(quota * a.scale))

        ds = load_dataset(
            ZH_REPO,
            name=config,
            revision=revisions[ZH_REPO],
            split="train",
            streaming=True
        ).shuffle(
            seed=a.seed,
            buffer_size=100
        )

        accepted = Counter()

        bar = tqdm(total=target, desc=config)

        for row in ds:

            instruction = clean(row.get("instruction"))
            extra = clean(row.get("input"))
            output = clean(row.get("output"))

            if not instruction or not output:
                rejected["empty_fields"] += 1
                continue

            prompt = instruction

            if extra:
                prompt += "\n\n" + extra

            messages = [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": output}
            ]

            split = accept(
                messages,
                "zh",
                f"COIG-CQIA/{config}"
            )

            if split:
                accepted[split] += 1

                if split == "train":
                    bar.update(1)

            if accepted["train"] >= target:
                break

        bar.close()

        print(config, dict(accepted), flush=True)

    # 英文指令数据
    for source_split in ["test_sft", "train_sft"]:

        ds = load_dataset(
            EN_REPO,
            revision=revisions[EN_REPO],
            split=source_split,
            streaming=True
        ).shuffle(
            seed=a.seed,
            buffer_size=100
        )

        accepted = Counter()

        targets = (
            {
                "val": max(1, round(500*a.scale)),
                "test": max(1, round(500*a.scale))
            }
            if source_split == "test_sft"
            else {
                "train": max(1, round(20000*a.scale))
            }
        )

        bar = tqdm(
            total=sum(targets.values()),
            desc=source_split
        )

        for row in ds:

            messages = normalize_messages(
                row.get("messages")
            )

            if messages is None:
                rejected["invalid_messages"] += 1
                continue

            if source_split == "train_sft":
                split = "train"
            else:
                h = digest(messages[0]["content"])
                split = "val" if int(h, 16) % 2 == 0 else "test"

            if accepted[split] >= targets[split]:
                continue

            result = accept(
                messages,
                "en",
                f"UltraChat/{source_split}",
                split
            )

            if result:
                accepted[result] += 1
                bar.update(1)

            if all(
                accepted[k] >= v
                for k, v in targets.items()
            ):
                break

        bar.close()

        print(source_split, dict(accepted), flush=True)

    statistics = {}

    for split, rows in records.items():

        if not rows:
            raise RuntimeError(
                f"Empty split: {split}"
            )

        rng.shuffle(rows)

        with open(
            out/f"{split}.jsonl",
            "w",
            encoding="utf8"
        ) as f:
            for row in rows:
                f.write(
                    json.dumps(
                        row,
                        ensure_ascii=False
                    ) + "\n"
                )

        statistics[split] = {
            "samples": len(rows),
            "languages": dict(Counter(
                r["language"] for r in rows
            )),
            "sources": dict(Counter(
                r["source"] for r in rows
            )),
            "sequence_tokens": sum(
                r["sequence_tokens"] for r in rows
            ),
            "assistant_tokens": sum(
                r["assistant_tokens"] for r in rows
            ),
            "multi_turn_samples": sum(
                len(r["messages"]) > 2
                for r in rows
            )
        }

    meta = {
        "context": a.context,
        "seed": a.seed,
        "scale": a.scale,
        "revisions": revisions,
        "tokenizer_sha256": hashlib.sha256(
            Path(a.tokenizer).read_bytes()
        ).hexdigest(),
        "statistics": statistics,
        "rejected": dict(rejected)
    }

    (out/"meta.json").write_text(
        json.dumps(
            meta,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf8"
    )

    print(json.dumps(
        meta,
        ensure_ascii=False,
        indent=2
    ))

    print("SFT raw dataset completed.")


if __name__ == "__main__":
    import sys

    main()

    sys.stdout.flush()
    sys.stderr.flush()

    os._exit(0)
