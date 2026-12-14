import pytest
import torch

from minimoe.infer.sampling import (
    SamplingConfig,
    apply_penalties,
    top_k_filter,
    top_p_filter,
    banned_ngram_tokens,
    sample_next_token,
)

pytestmark = pytest.mark.cpu


@pytest.fixture
def logits():
    return torch.tensor([4.0, 3.0, 2.0, 1.0, -2.0])


def test_greedy(logits):
    c = SamplingConfig(temperature=0)
    assert sample_next_token(logits, [], c) == 0


def test_top_k(logits):
    x = top_k_filter(logits, 2)
    assert torch.isfinite(x).sum().item() == 2


def test_top_p(logits):
    x = top_p_filter(logits, 0.8)
    assert torch.isfinite(x).sum().item() == 2


def test_repetition_penalty(logits):
    c = SamplingConfig(repetition_penalty=2.0)
    x = apply_penalties(logits, [0, 4], c)

    assert x[0].item() == 2.0
    assert x[4].item() == -4.0


def test_frequency_penalty(logits):
    c = SamplingConfig(frequency_penalty=0.5)
    x = apply_penalties(logits, [0, 0, 0], c)

    assert x[0].item() == 2.5


def test_presence_penalty(logits):
    c = SamplingConfig(presence_penalty=0.5)
    x = apply_penalties(logits, [0, 0, 0], c)

    assert x[0].item() == 3.5


def test_no_repeat_ngram():
    banned = banned_ngram_tokens(
        [1, 2, 3, 1, 2],
        3,
    )
    assert banned == [3]


def test_combined_sampling(logits):
    torch.manual_seed(42)

    c = SamplingConfig(
        temperature=0.8,
        top_k=3,
        top_p=0.9,
        repetition_penalty=1.2,
        no_repeat_ngram_size=3,
    )

    for _ in range(1000):
        token = sample_next_token(
            logits,
            [0, 1, 2],
            c,
        )
        assert 0 <= token < len(logits)
