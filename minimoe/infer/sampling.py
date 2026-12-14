from dataclasses import dataclass

import torch


@dataclass
class SamplingConfig:

    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0

    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0

    no_repeat_ngram_size: int = 0

    def __post_init__(self):

        assert self.temperature >= 0
        assert self.top_k >= 0
        assert 0 < self.top_p <= 1
        assert self.repetition_penalty > 0
        assert self.no_repeat_ngram_size >= 0


def banned_ngram_tokens(history, n):

    if n <= 0 or len(history) < n-1:
        return []

    if n == 1:
        return list(set(history))

    prefix = tuple(history[-(n-1):])

    banned = set()

    for i in range(len(history)-n+1):

        if tuple(history[i:i+n-1]) == prefix:
            banned.add(history[i+n-1])

    return list(banned)


def apply_penalties(logits, history, config):

    logits = logits.clone().float()

    if not history:
        return logits

    tokens = torch.tensor(
        history,
        device=logits.device,
        dtype=torch.long
    )

    unique, counts = torch.unique(
        tokens,
        return_counts=True
    )

    penalty = config.repetition_penalty

    if penalty != 1.0:

        scores = logits[unique]

        logits[unique] = torch.where(
            scores < 0,
            scores * penalty,
            scores / penalty
        )

    if config.frequency_penalty != 0:

        logits[unique] -= (
            counts.float()
            * config.frequency_penalty
        )

    if config.presence_penalty != 0:

        logits[unique] -= config.presence_penalty

    banned = banned_ngram_tokens(
        history,
        config.no_repeat_ngram_size
    )

    if banned:
        logits[banned] = float("-inf")

    return logits


def top_k_filter(logits, k):

    if k <= 0 or k >= logits.numel():
        return logits

    values, indices = torch.topk(logits, k)

    result = torch.full_like(
        logits,
        float("-inf")
    )

    result.scatter_(0, indices, values)

    return result


def top_p_filter(logits, p):

    if p >= 1.0:
        return logits

    sorted_logits, sorted_indices = torch.sort(
        logits,
        descending=True
    )

    probs = torch.softmax(
        sorted_logits,
        dim=-1
    )

    cumulative = torch.cumsum(
        probs,
        dim=-1
    )

    remove = cumulative > p

    remove[1:] = remove[:-1].clone()
    remove[0] = False

    sorted_logits[remove] = float("-inf")

    result = torch.full_like(
        logits,
        float("-inf")
    )

    result.scatter_(
        0,
        sorted_indices,
        sorted_logits
    )

    return result


def sample_next_token(logits, history, config):

    assert logits.ndim == 1

    logits = apply_penalties(
        logits,
        history,
        config
    )

    if not torch.isfinite(logits).any():
        raise RuntimeError("No valid candidate tokens")

    if config.temperature == 0:

        return torch.argmax(
            logits
        ).item()

    logits = logits / config.temperature

    logits = top_k_filter(
        logits,
        config.top_k
    )

    logits = top_p_filter(
        logits,
        config.top_p
    )

    probs = torch.softmax(
        logits,
        dim=-1
    )

    return torch.multinomial(
        probs,
        num_samples=1
    ).item()
