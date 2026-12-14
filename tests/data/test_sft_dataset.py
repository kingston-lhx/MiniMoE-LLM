import json

import pytest

from minimoe.data_pipeline.sft import SFTDataset

pytestmark = [
    pytest.mark.cpu,
    pytest.mark.integration,
]


def test_single_turn_encoding(
    toy_sft_data, toy_tokenizer
):
    ds = SFTDataset(
        toy_sft_data / "train.jsonl",
        toy_tokenizer,
        context=32,
    )

    assert ds[0]["input_ids"] == [
        1, 3, 6, 7, 4, 8, 9
    ]

    assert ds[0]["labels"] == [
        -100, -100, -100, -100, 8, 9, 2
    ]


def test_multi_turn_encoding(
    toy_sft_data, toy_tokenizer
):
    ds = SFTDataset(
        toy_sft_data / "train.jsonl",
        toy_tokenizer,
        context=32,
    )

    assert ds[1]["input_ids"] == [
        1, 3, 11, 4, 10, 2, 3, 6, 4, 7
    ]

    assert ds[1]["labels"] == [
        -100, -100, -100, 10, 2,
        -100, -100, -100, 7, 2
    ]


def test_dataset_statistics(
    toy_sft_data, toy_tokenizer
):
    ds = SFTDataset(
        toy_sft_data / "train.jsonl",
        toy_tokenizer,
        context=32,
    )

    assert len(ds) == 2
    assert ds.lengths == [7, 10]

    supervised = sum(
        sum(t != -100 for t in s["labels"])
        for s in ds
    )

    assert supervised == 7


def test_context_boundary(
    toy_sft_data, toy_tokenizer
):
    ds = SFTDataset(
        toy_sft_data / "train.jsonl",
        toy_tokenizer,
        context=7,
    )

    assert len(ds) == 1
    assert ds.lengths == [7]


def test_empty_dataset_rejected(
    tmp_path, toy_tokenizer
):
    path = tmp_path / "empty.jsonl"
    path.write_text("")

    with pytest.raises(
        ValueError,
        match="Empty SFT dataset",
    ):
        SFTDataset(path, toy_tokenizer)


def test_unsupported_role(
    tmp_path, toy_tokenizer
):
    path = tmp_path / "invalid.jsonl"

    path.write_text(json.dumps({
        "messages": [
            {"role": "system", "content": "hello"}
        ]
    }) + "\n")

    with pytest.raises(
        ValueError,
        match="Unsupported role",
    ):
        SFTDataset(path, toy_tokenizer)


def test_no_supervised_tokens(
    tmp_path, toy_tokenizer
):
    path = tmp_path / "user_only.jsonl"

    path.write_text(json.dumps({
        "messages": [
            {"role": "user", "content": "hello"}
        ]
    }) + "\n")

    with pytest.raises(AssertionError):
        SFTDataset(path, toy_tokenizer)
