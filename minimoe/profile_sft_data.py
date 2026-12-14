import json
import time
import hashlib
from itertools import islice
from tokenizers import Tokenizer

tok = Tokenizer.from_file(
    "data/processed/pretrain_1b/tokenizer.json"
)

vocab_size = tok.get_vocab_size()

with open("data/sft_raw_50k/train.jsonl", encoding="utf8") as f:

    for batch_id in range(5):

        print(f"\n===== Batch {batch_id+1} =====", flush=True)

        start = time.perf_counter()

        lines = list(islice(f, 128))

        print("File read:", time.perf_counter()-start)

        start = time.perf_counter()

        rows = [json.loads(line) for line in lines]

        print("JSON parse:", time.perf_counter()-start)

        texts = [
            m["content"]
            for r in rows
            for m in r["messages"]
        ]

        start = time.perf_counter()

        enc = tok.encode_batch(
            texts,
            add_special_tokens=False
        )

        print("Tokenizer:", time.perf_counter()-start)

        start = time.perf_counter()

        for row in rows:

            ph = hashlib.sha256(
                row["messages"][0]["content"].encode("utf8")
            ).hexdigest()

            dh = hashlib.sha256(
                json.dumps(
                    row["messages"],
                    ensure_ascii=False,
                    sort_keys=True
                ).encode("utf8")
            ).hexdigest()

            assert ph == row["prompt_hash"]
            assert dh == row["dialogue_hash"]

        print("SHA256:", time.perf_counter()-start)

        start = time.perf_counter()

        for e in enc:
            assert all(
                0 <= t < tok.get_vocab_size()
                for t in e.ids
            )

        print(
            "Original token check:",
            time.perf_counter()-start,
            flush=True
        )

        start = time.perf_counter()

        for e in enc:
            assert all(
                0 <= t < vocab_size
                for t in e.ids
            )

        print(
            "Optimized token check:",
            time.perf_counter()-start,
            flush=True
        )
