import json
import sys
import hashlib

import numpy as np
import pytest

from minimoe.data_pipeline.sft import (
    SFTDataset,
    PretokenizedSFTDataset,
)

from minimoe.data_pipeline import sft_tokens

pytestmark = [
    pytest.mark.cpu,
    pytest.mark.integration,
]


@pytest.fixture
def converted(
    tmp_path,
    toy_sft_data,
    toy_tokenizer,
    monkeypatch,
):
    out = tmp_path / "processed"

    monkeypatch.setattr(sys, "argv", [
        "sft_tokens",
        "--data", str(toy_sft_data),
        "--tokenizer", str(toy_tokenizer),
        "--out", str(out),
        "--batch", "1",
    ])

    sft_tokens.main()

    return out


@pytest.mark.parametrize(
    "split", ["train", "val", "test"]
)
def test_raw_mmap_equivalence(
    converted,
    toy_sft_data,
    toy_tokenizer,
    split,
):
    original = SFTDataset(
        toy_sft_data / f"{split}.jsonl",
        toy_tokenizer,
        context=32,
    )

    cached = PretokenizedSFTDataset(
        converted, split
    )

    assert len(original) == len(cached)
    assert original.lengths == cached.lengths

    for i in range(len(original)):
        assert original[i] == cached[i]


def test_storage_format(converted):

    ds = PretokenizedSFTDataset(
        converted, "train"
    )

    assert isinstance(ds.ids, np.memmap)
    assert isinstance(ds.mask, np.memmap)
    assert isinstance(ds.offsets, np.memmap)

    assert ds.ids.dtype == np.uint16
    assert ds.mask.dtype == np.bool_
    assert ds.offsets.dtype == np.int64

    assert ds.offsets.tolist() == [0, 8, 19]

    assert len(ds.ids) == 19
    assert int(ds.mask.sum()) == 7

    assert ds.ids.max() < ds.meta["vocab_size"]


def test_index_boundaries(converted):

    ds = PretokenizedSFTDataset(
        converted, "train"
    )

    assert ds[-1] == ds[len(ds) - 1]

    with pytest.raises(IndexError):
        ds[len(ds)]

    with pytest.raises(IndexError):
        ds[-len(ds) - 1]


def test_file_fingerprints(converted):

    meta = json.loads(
        (converted / "meta.json").read_text()
    )

    assert len(meta["file_hashes"]) == 9

    for filename, expected in meta["file_hashes"].items():

        actual = hashlib.sha256(
            (converted / filename).read_bytes()
        ).hexdigest()

        assert actual == expected


def test_tokenizer_fingerprint_mismatch(
    tmp_path,
    toy_sft_data,
    toy_tokenizer,
    monkeypatch,
):
    with open(toy_tokenizer, "ab") as f:
        f.write(b"\n")

    out = tmp_path / "invalid"

    monkeypatch.setattr(sys, "argv", [
        "sft_tokens",
        "--data", str(toy_sft_data),
        "--tokenizer", str(toy_tokenizer),
        "--out", str(out),
    ])

    with pytest.raises(AssertionError):
        sft_tokens.main()

    assert not out.exists()
