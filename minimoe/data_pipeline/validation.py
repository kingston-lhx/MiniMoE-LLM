import json
import hashlib
import argparse
from pathlib import Path
from collections import Counter
from itertools import islice

import numpy as np
from tqdm import tqdm
from tokenizers import Tokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--batch", type=int, default=128)
    a = p.parse_args()

    root = Path(a.data)
    meta = json.loads((root/"meta.json").read_text())

    assert hashlib.sha256(
        Path(a.tokenizer).read_bytes()
    ).hexdigest() == meta["tokenizer_sha256"]

    tok = Tokenizer.from_file(a.tokenizer)
    vocab_size = tok.get_vocab_size()

    prompts = set()
    dialogues = set()

    for split in ["train", "val", "test"]:

        stats = meta["statistics"][split]

        lengths = []
        supervised = 0
        multi_turn = 0
        languages = Counter()
        count = 0

        with open(root/f"{split}.jsonl", encoding="utf8") as f:

            bar = tqdm(
                total=stats["samples"],
                desc=f"Verifying {split}",
                unit="sample"
            )

            while True:

                lines = list(islice(f, a.batch))

                if not lines:
                    break

                rows = [json.loads(line) for line in lines]

                texts = [
                    m["content"]
                    for row in rows
                    for m in row["messages"]
                ]

                encodings = iter(tok.encode_batch(
                    texts,
                    add_special_tokens=False
                ))

                for row in rows:

                    messages = row["messages"]

                    assert len(messages) >= 2
                    assert len(messages) % 2 == 0

                    ph = hashlib.sha256(
                        messages[0]["content"].encode("utf8")
                    ).hexdigest()

                    dh = hashlib.sha256(
                        json.dumps(
                            messages,
                            ensure_ascii=False,
                            sort_keys=True
                        ).encode("utf8")
                    ).hexdigest()

                    assert ph == row["prompt_hash"]
                    assert dh == row["dialogue_hash"]

                    assert ph not in prompts
                    assert dh not in dialogues

                    prompts.add(ph)
                    dialogues.add(dh)

                    length = 1
                    answer_tokens = 0

                    for i, m in enumerate(messages):

                        expected = (
                            "user" if i % 2 == 0
                            else "assistant"
                        )

                        assert m["role"] == expected
                        assert m["content"].strip()

                        ids = next(encodings).ids

                        assert all(
                            0 <= t < vocab_size
                            for t in ids
                        )

                        length += len(ids) + 1

                        if expected == "assistant":
                            length += 1
                            answer_tokens += len(ids) + 1

                    assert length == row["sequence_tokens"]
                    assert answer_tokens == row["assistant_tokens"]
                    assert length <= meta["context"] + 1

                    lengths.append(length - 1)
                    supervised += answer_tokens
                    languages[row["language"]] += 1
                    multi_turn += len(messages) > 2
                    count += 1

                assert next(encodings, None) is None

                bar.update(len(rows))

            bar.close()

        assert count == stats["samples"]
        assert supervised == stats["assistant_tokens"]
        assert sum(lengths) + count == stats["sequence_tokens"]
        assert dict(languages) == stats["languages"]
        assert multi_turn == stats["multi_turn_samples"]

        print(json.dumps({
            "split": split,
            "samples": count,
            "languages": dict(languages),
            "supervised_tokens": supervised,
            "multi_turn_samples": multi_turn,
            "mean_length": float(np.mean(lengths)),
            "p50_length": float(np.percentile(lengths, 50)),
            "p90_length": float(np.percentile(lengths, 90)),
            "p99_length": float(np.percentile(lengths, 99)),
            "max_length": max(lengths),
            "status": "PASS"
        }, indent=2), flush=True)

    print("Prompt overlap: 0")
    print("Dialogue overlap: 0")
    print("Tokenizer consistency: PASS")
    print("All SFT dataset checks passed.")


if __name__ == "__main__":
    main()
