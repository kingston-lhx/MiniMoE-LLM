import pytest

from minimoe.data_pipeline.sft import (
    LengthBucketSampler,
)

pytestmark = pytest.mark.cpu


@pytest.fixture
def lengths():
    return [
        (i * 17) % 128 + 1
        for i in range(103)
    ]


def test_full_coverage(lengths):

    sampler = LengthBucketSampler(
        lengths,
        batch_size=8,
        bucket_size=32,
    )

    batches = list(sampler)
    indices = [
        i for batch in batches for i in batch
    ]

    assert sorted(indices) == list(range(len(lengths)))
    assert len(batches) == len(sampler) == 13
    assert all(1 <= len(b) <= 8 for b in batches)


def test_same_seed_reproducibility(lengths):

    a = LengthBucketSampler(lengths, 8, 32, 42)
    b = LengthBucketSampler(lengths, 8, 32, 42)

    assert list(a) == list(b)
    assert list(a) == list(a)


def test_epoch_changes_order(lengths):

    sampler = LengthBucketSampler(lengths, 8, 32)

    first = list(sampler)

    sampler.set_epoch(1)
    second = list(sampler)

    assert first != second

    sampler.set_epoch(0)
    assert list(sampler) == first


def test_lengths_sorted_within_batch(lengths):

    sampler = LengthBucketSampler(lengths, 8, 32)

    for batch in sampler:

        values = [lengths[i] for i in batch]

        assert values == sorted(values)


@pytest.mark.parametrize("bucket_size", [4, 10])
def test_invalid_bucket_size(lengths, bucket_size):

    with pytest.raises(AssertionError):
        LengthBucketSampler(
            lengths,
            batch_size=8,
            bucket_size=bucket_size,
        )
