import json
import hashlib

import pytest

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace


@pytest.fixture
def toy_tokenizer(tmp_path):

    vocab = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "<user>": 3,
        "<assistant>": 4,
        "<unk>": 5,
        "hello": 6,
        "world": 7,
        "good": 8,
        "morning": 9,
        "answer": 10,
        "question": 11,
    }

    tokenizer = Tokenizer(
        WordLevel(vocab, unk_token="<unk>")
    )

    tokenizer.pre_tokenizer = Whitespace()

    path = tmp_path / "tokenizer.json"

    tokenizer.save(str(path))

    return path


@pytest.fixture
def toy_sft_data(tmp_path, toy_tokenizer):

    root = tmp_path / "raw"
    root.mkdir()

    rows = [
        {
            "messages": [
                {"role": "user", "content": "hello world"},
                {"role": "assistant", "content": "good morning"},
            ],
            "sequence_tokens": 8,
            "assistant_tokens": 3,
        },
        {
            "messages": [
                {"role": "user", "content": "question"},
                {"role": "assistant", "content": "answer"},
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "world"},
            ],
            "sequence_tokens": 11,
            "assistant_tokens": 4,
        },
    ]

    meta = {
        "context": 32,
        "tokenizer_sha256": hashlib.sha256(
            toy_tokenizer.read_bytes()
        ).hexdigest(),
        "revisions": {"synthetic": "v1"},
        "statistics": {},
    }

    for split in ["train", "val", "test"]:

        with open(root / f"{split}.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

        meta["statistics"][split] = {
            "samples": len(rows),
            "sequence_tokens": sum(
                r["sequence_tokens"] for r in rows
            ),
            "assistant_tokens": sum(
                r["assistant_tokens"] for r in rows
            ),
        }

    (root / "meta.json").write_text(
        json.dumps(meta)
    )

    return root
