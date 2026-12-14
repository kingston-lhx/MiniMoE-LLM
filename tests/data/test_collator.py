import pytest
import torch

from minimoe.data_pipeline.sft import (
    SFTDataset,
    SFTCollator,
)

pytestmark = [
    pytest.mark.cpu,
    pytest.mark.integration,
]


@pytest.fixture
def samples(toy_sft_data, toy_tokenizer):

    ds = SFTDataset(
        toy_sft_data / "train.jsonl",
        toy_tokenizer,
        context=32,
    )

    return list(ds)


@pytest.mark.parametrize(
    "multiple,expected",
    [(1, 10), (4, 12), (8, 16)],
)
def test_padding_alignment(
    samples, multiple, expected
):
    batch = SFTCollator(
        pad_id=0,
        context=32,
        multiple=multiple,
    )(samples)

    assert batch["input_ids"].shape == (2, expected)
    assert batch["labels"].shape == (2, expected)
    assert batch["attention_mask"].shape == (2, expected)


def test_padding_values(samples):

    batch = SFTCollator(0, context=32)(samples)

    x = batch["input_ids"]
    y = batch["labels"]
    mask = batch["attention_mask"]

    assert x.dtype == torch.long
    assert y.dtype == torch.long
    assert mask.dtype == torch.bool

    assert torch.all(x[~mask] == 0)
    assert torch.all(y[~mask] == -100)

    assert mask.sum().item() == 17
    assert (y != -100).sum().item() == 7


def test_original_tokens_preserved(samples):

    batch = SFTCollator(0, context=32)(samples)

    for i, sample in enumerate(samples):

        n = len(sample["input_ids"])

        assert batch["input_ids"][i, :n].tolist() == (
            sample["input_ids"]
        )

        assert batch["labels"][i, :n].tolist() == (
            sample["labels"]
        )

        assert batch["attention_mask"][i, :n].all()


def test_context_cap(samples):

    batch = SFTCollator(
        0, context=10, multiple=8
    )(samples)

    assert batch["input_ids"].shape == (2, 10)
