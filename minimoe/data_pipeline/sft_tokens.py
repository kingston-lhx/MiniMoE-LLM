import json
import shutil
import hashlib
import argparse

from pathlib import Path
from itertools import islice

import numpy as np
from tqdm import tqdm
from tokenizers import Tokenizer


def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)

    return h.hexdigest()


def main():

    p = argparse.ArgumentParser()

    p.add_argument("--data", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=512)

    a = p.parse_args()

    root = Path(a.data)
    out = Path(a.out)

    meta = json.loads((root/"meta.json").read_text())

    assert sha256(a.tokenizer) == meta["tokenizer_sha256"]

    tok = Tokenizer.from_file(a.tokenizer)

    vocab_size = tok.get_vocab_size()

    assert vocab_size <= 65536

    bos = tok.token_to_id("<bos>")
    eos = tok.token_to_id("<eos>")
    user = tok.token_to_id("<user>")
    assistant = tok.token_to_id("<assistant>")
    pad = tok.token_to_id("<pad>")

    assert all(
        t is not None
        for t in [bos, eos, user, assistant, pad]
    )

    out.mkdir(parents=True, exist_ok=False)

    shutil.copyfile(
        a.tokenizer,
        out/"tokenizer.json"
    )

    result = {
        "storage": "flattened_sft_v1",
        "context": meta["context"],
        "vocab_size": vocab_size,
        "pad_id": pad,
        "tokenizer_sha256": meta["tokenizer_sha256"],
        "source_revisions": meta["revisions"],
        "statistics": {},
        "source_hashes": {},
        "file_hashes": {}
    }

    for split in ["train", "val", "test"]:

        source = root/f"{split}.jsonl"

        stats = meta["statistics"][split]

        total = stats["sequence_tokens"]

        ids = np.lib.format.open_memmap(
            out/f"{split}_ids.npy",
            mode="w+",
            dtype=np.uint16,
            shape=(total,)
        )

        mask = np.lib.format.open_memmap(
            out/f"{split}_mask.npy",
            mode="w+",
            dtype=np.bool_,
            shape=(total,)
        )

        offsets = np.zeros(
            stats["samples"]+1,
            dtype=np.int64
        )

        pos = 0
        count = 0
        supervised = 0

        with open(source, encoding="utf8") as f:

            bar = tqdm(
                total=stats["samples"],
                desc=f"Encoding {split}"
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

                enc = iter(tok.encode_batch(
                    texts,
                    add_special_tokens=False
                ))

                for row in rows:

                    seq = [bos]
                    supervision = [False]

                    for m in row["messages"]:

                        tokens = next(enc).ids

                        if m["role"] == "user":

                            seq.extend([user] + tokens)

                            supervision.extend(
                                [False] * (len(tokens)+1)
                            )

                        elif m["role"] == "assistant":

                            seq.extend(
                                [assistant] + tokens + [eos]
                            )

                            supervision.extend(
                                [False]
                                + [True] * (len(tokens)+1)
                            )

                        else:
                            raise ValueError(m["role"])

                    n = len(seq)
                    k = sum(supervision)

                    assert n == row["sequence_tokens"]
                    assert k == row["assistant_tokens"]
                    assert n <= meta["context"]+1

                    assert all(
                        0 <= t < vocab_size for t in seq
                    )

                    ids[pos:pos+n] = seq
                    mask[pos:pos+n] = supervision

                    pos += n
                    count += 1
                    supervised += k

                    offsets[count] = pos

                assert next(enc, None) is None

                bar.update(len(rows))

            bar.close()

        assert pos == total
        assert count == stats["samples"]
        assert supervised == stats["assistant_tokens"]

        ids.flush()
        mask.flush()

        del ids, mask

        np.save(
            out/f"{split}_offsets.npy",
            offsets
        )

        result["statistics"][split] = stats

        result["source_hashes"][source.name] = sha256(source)

        for suffix in ["ids", "mask", "offsets"]:

            filename = f"{split}_{suffix}.npy"

            result["file_hashes"][filename] = sha256(
                out/filename
            )

        print(
            split,
            "samples:", count,
            "tokens:", pos,
            "supervised:", supervised,
            "PASS"
        )

    (out/"meta.json").write_text(
        json.dumps(result, indent=2)
    )

    print("Pretokenized SFT dataset completed.")


if __name__ == "__main__":
    main()
