import pytest
import torch

from minimoe.peft.lora import (
    LoRALinear,
    inject_lora,
    parameter_statistics,
)

pytestmark = [
    pytest.mark.cpu,
    pytest.mark.integration,
]

TARGETS = [
    "attention",
    "expert",
    "attention_expert",
]


@pytest.mark.parametrize("target", TARGETS)
def test_injection_equivalence(
    tiny_model, tiny_batch, target
):
    tiny_model.eval()
    x = tiny_batch["input_ids"]

    with torch.no_grad():
        original = tiny_model(x)["logits"].clone()

    names = inject_lora(
        tiny_model,
        target=target,
        rank=8,
        alpha=16,
        dropout=0,
    )

    assert names

    assert len(names) == sum(
        isinstance(m, LoRALinear)
        for m in tiny_model.modules()
    )

    with torch.no_grad():
        actual = tiny_model(x)["logits"]

    torch.testing.assert_close(
        original, actual,
        atol=1e-6, rtol=1e-5,
    )

    stats = parameter_statistics(tiny_model)

    assert 0 < stats["trainable"] < stats["total"]

    for name, param in tiny_model.named_parameters():
        assert param.requires_grad == (
            "lora_A" in name or "lora_B" in name
        )


@pytest.mark.parametrize("target", TARGETS)
def test_training_and_frozen_weights(
    tiny_model, tiny_batch, target
):
    inject_lora(
        tiny_model,
        target=target,
        rank=8,
        alpha=16,
    )

    frozen = {
        n: p.detach().clone()
        for n, p in tiny_model.named_parameters()
        if not p.requires_grad
    }

    trainable = [
        p for p in tiny_model.parameters()
        if p.requires_grad
    ]

    before = [p.detach().clone() for p in trainable]

    optimizer = torch.optim.AdamW(
        trainable, lr=1e-3,
    )

    for _ in range(2):
        result = tiny_model(
            tiny_batch["input_ids"],
            tiny_batch["labels"],
            attention_mask=tiny_batch["attention_mask"],
        )

        assert torch.isfinite(result["loss"])

        result["loss"].backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    assert any(
        not torch.equal(a, b)
        for a, b in zip(before, trainable)
    )

    for name, param in tiny_model.named_parameters():
        if name in frozen:
            assert param.grad is None
            assert torch.equal(param, frozen[name])


def test_router_trainable(tiny_model):
    inject_lora(
        tiny_model,
        target="attention_expert",
        train_router=True,
    )

    routers = [
        p for n, p in tiny_model.named_parameters()
        if ".router." in n
    ]

    assert routers
    assert all(p.requires_grad for p in routers)


def test_duplicate_injection_rejected(tiny_model):
    inject_lora(tiny_model)

    with pytest.raises(
        RuntimeError,
        match="LoRA already injected",
    ):
        inject_lora(tiny_model)


def test_invalid_target(tiny_model):
    with pytest.raises(ValueError):
        inject_lora(tiny_model, target="invalid")
