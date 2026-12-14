import pytest
import torch

from minimoe.infer.engine import generate
from minimoe.infer.generation import generate_advanced
from minimoe.infer.sampling import SamplingConfig

pytestmark = [
    pytest.mark.cpu,
    pytest.mark.integration,
]


@pytest.fixture
def prompt():
    return torch.tensor([[1, 5, 8, 12]])


@pytest.fixture
def greedy():
    return SamplingConfig(temperature=0)


def test_cache_generation_equivalence(tiny_model, prompt):
    tiny_model.eval()

    cached = generate(
        tiny_model, prompt,
        n=8, use_cache=True,
    )

    uncached = generate(
        tiny_model, prompt,
        n=8, use_cache=False,
    )

    assert cached.shape == (1, 8)
    assert torch.equal(cached, uncached)


def test_advanced_cache_equivalence(
    tiny_model, prompt, greedy
):
    a = generate_advanced(
        tiny_model, prompt,
        config=greedy,
        max_new_tokens=8,
        use_cache=True,
    )

    b = generate_advanced(
        tiny_model, prompt,
        config=greedy,
        max_new_tokens=8,
        use_cache=False,
    )

    assert a["token_ids"] == b["token_ids"]
    assert a["generated_tokens"] == 8


def test_eos_stopping(tiny_model, prompt, greedy):
    tiny_model.eval()

    with torch.no_grad():
        eos_id = tiny_model(prompt)["logits"][
            0, -1
        ].argmax().item()

    result = generate_advanced(
        tiny_model, prompt,
        config=greedy,
        max_new_tokens=8,
        eos_id=eos_id,
    )

    assert result["generated_tokens"] == 1
    assert result["token_ids"] == [eos_id]
    assert result["finish_reason"] == "eos"


def test_minimum_generation_length(
    tiny_model, prompt, greedy
):
    tiny_model.eval()

    with torch.no_grad():
        eos_id = tiny_model(prompt)["logits"][
            0, -1
        ].argmax().item()

    result = generate_advanced(
        tiny_model, prompt,
        config=greedy,
        max_new_tokens=8,
        min_new_tokens=4,
        eos_id=eos_id,
    )

    assert result["generated_tokens"] >= 4
    assert eos_id not in result["token_ids"][:4]


def test_context_limit(tiny_model, greedy):
    context = tiny_model.c.context

    prompt = torch.ones(
        (1, context - 2),
        dtype=torch.long,
    )

    result = generate_advanced(
        tiny_model, prompt,
        config=greedy,
        max_new_tokens=8,
    )

    assert result["generated_tokens"] == 2
    assert result["finish_reason"] == "context_length"


def test_invalid_prompt(tiny_model, greedy):
    prompt = torch.empty(
        (1, 0),
        dtype=torch.long,
    )

    with pytest.raises(
        ValueError,
        match="Invalid prompt length",
    ):
        generate_advanced(
            tiny_model, prompt,
            config=greedy,
        )


def test_banned_tokens(tiny_model, prompt, greedy):
    result = generate_advanced(
        tiny_model, prompt,
        config=greedy,
        max_new_tokens=8,
        banned_token_ids=[0, 1, 2, 3],
    )

    assert not set(result["token_ids"]) & {0, 1, 2, 3}


def test_sampling_reproducibility(tiny_model, prompt):
    config = SamplingConfig(
        temperature=0.8,
        top_k=20,
        top_p=0.9,
    )

    def run():
        torch.manual_seed(42)

        return generate_advanced(
            tiny_model, prompt,
            config=config,
            max_new_tokens=8,
        )["token_ids"]

    assert run() == run()


def test_generation_metrics(tiny_model, prompt, greedy):
    result = generate_advanced(
        tiny_model, prompt,
        config=greedy,
        max_new_tokens=8,
    )

    assert result["prompt_tokens"] == 4
    assert result["generated_tokens"] == 8
    assert result["elapsed_seconds"] > 0
    assert result["ttft_ms"] >= 0
    assert result["tpot_ms"] >= 0
    assert result["end_to_end_tokens_per_sec"] > 0
    assert result["finish_reason"] == "length"
