import torch

from sampling import (
    SamplingConfig,
    apply_penalties,
    top_k_filter,
    top_p_filter,
    banned_ngram_tokens,
    sample_next_token
)

torch.manual_seed(42)

logits = torch.tensor(
    [4.0, 3.0, 2.0, 1.0, -2.0]
)

# 1. Greedy Search

c = SamplingConfig(temperature=0)

assert sample_next_token(logits, [], c) == 0

print("Greedy Search: PASS")

# 2. Top-K

x = top_k_filter(logits, 2)

assert torch.isfinite(x).sum().item() == 2

print("Top-K: PASS")

# 3. Top-P

x = top_p_filter(logits, 0.8)

assert torch.isfinite(x).sum().item() == 2

print("Top-P: PASS")

# 4. Repetition Penalty

c = SamplingConfig(repetition_penalty=2.0)

x = apply_penalties(logits, [0, 4], c)

assert x[0].item() == 2.0
assert x[4].item() == -4.0

print("Repetition Penalty: PASS")

# 5. Frequency Penalty

c = SamplingConfig(frequency_penalty=0.5)

x = apply_penalties(logits, [0, 0, 0], c)

assert x[0].item() == 2.5

print("Frequency Penalty: PASS")

# 6. Presence Penalty

c = SamplingConfig(presence_penalty=0.5)

x = apply_penalties(logits, [0, 0, 0], c)

assert x[0].item() == 3.5

print("Presence Penalty: PASS")

# 7. No-repeat N-gram

banned = banned_ngram_tokens(
    [1, 2, 3, 1, 2],
    3
)

assert banned == [3]

print("No-repeat N-gram: PASS")

# 8. Combined Sampling

c = SamplingConfig(
    temperature=0.8,
    top_k=3,
    top_p=0.9,
    repetition_penalty=1.2,
    no_repeat_ngram_size=3
)

for _ in range(1000):

    token = sample_next_token(
        logits,
        [0, 1, 2],
        c
    )

    assert 0 <= token < len(logits)

print("Combined Sampling: PASS")

print("All sampling tests passed.")
