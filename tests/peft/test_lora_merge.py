import pytest
import torch

from minimoe.peft.lora import (
    LoRALinear,
    inject_lora,
    merge_lora,
    unmerge_lora,
    merge_and_unload,
)

pytestmark = [
    pytest.mark.cpu,
    pytest.mark.integration,
]


@pytest.fixture
def adapted_model(tiny_model):
    inject_lora(
        tiny_model,
        target="attention_expert",
        rank=8,
        alpha=16,
    )

    # Avoid a trivial zero-adapter equivalence test.
    with torch.no_grad():
        for module in tiny_model.modules():
            if isinstance(module, LoRALinear):
                module.lora_B.normal_(0, 0.01)

    return tiny_model.eval()


@torch.no_grad()
def test_merge_equivalence(adapted_model, tiny_batch):
    x = tiny_batch["input_ids"]

    before = adapted_model(x)["logits"]

    merge_lora(adapted_model)

    after = adapted_model(x)["logits"]

    torch.testing.assert_close(
        before, after,
        atol=1e-5, rtol=1e-5,
    )


@torch.no_grad()
def test_unmerge_equivalence(adapted_model, tiny_batch):
    x = tiny_batch["input_ids"]

    before = adapted_model(x)["logits"]

    merge_lora(adapted_model)
    unmerge_lora(adapted_model)

    after = adapted_model(x)["logits"]

    torch.testing.assert_close(
        before, after,
        atol=1e-5, rtol=1e-5,
    )


@torch.no_grad()
def test_merge_and_unload(adapted_model, tiny_batch):
    x = tiny_batch["input_ids"]

    before = adapted_model(x)["logits"]

    model = merge_and_unload(adapted_model)

    assert not any(
        isinstance(m, LoRALinear)
        for m in model.modules()
    )

    after = model(x)["logits"]

    torch.testing.assert_close(
        before, after,
        atol=1e-5, rtol=1e-5,
    )
