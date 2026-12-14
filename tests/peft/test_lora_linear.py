import pytest
import torch
import torch.nn as nn

from minimoe.peft.lora import LoRALinear

pytestmark = pytest.mark.cpu


@pytest.fixture
def lora_case():
    torch.manual_seed(42)

    base = nn.Linear(512, 1536, bias=False)
    x = torch.randn(2, 16, 512)

    original = base(x).detach().clone()
    original_weight = base.weight.detach().clone()

    layer = LoRALinear(
        base,
        rank=8,
        alpha=16,
        dropout=0,
    )

    return base, layer, x, original, original_weight


def test_initialization_equivalence(lora_case):
    base, layer, x, original, _ = lora_case

    assert torch.equal(original, layer(x))


def test_trainable_parameter_count(lora_case):
    _, layer, _, _, _ = lora_case

    trainable = sum(
        p.numel()
        for p in layer.parameters()
        if p.requires_grad
    )

    assert trainable == 8 * (512 + 1536)


def test_parameter_freezing(lora_case):
    base, layer, _, _, _ = lora_case

    assert not base.weight.requires_grad
    assert layer.lora_A.requires_grad
    assert layer.lora_B.requires_grad


def test_gradient_propagation(lora_case):
    base, layer, x, _, original_weight = lora_case

    optimizer = torch.optim.AdamW(
        [layer.lora_A, layer.lora_B],
        lr=1e-3,
        weight_decay=0,
    )

    layer(x).square().mean().backward()

    assert base.weight.grad is None
    assert layer.lora_A.grad is not None
    assert layer.lora_B.grad is not None

    assert layer.lora_A.grad.abs().sum() == 0
    assert layer.lora_B.grad.abs().sum() > 0

    optimizer.step()
    optimizer.zero_grad()

    assert torch.equal(original_weight, base.weight)

    layer(x).square().mean().backward()

    assert layer.lora_A.grad.abs().sum() > 0


@pytest.fixture
def trained_lora(lora_case):
    _, layer, x, _, _ = lora_case

    optimizer = torch.optim.AdamW(
        [layer.lora_A, layer.lora_B],
        lr=1e-3,
        weight_decay=0,
    )

    layer(x).square().mean().backward()
    optimizer.step()
    optimizer.zero_grad()

    layer.eval()

    return layer, x


def test_merge_equivalence(trained_lora):
    layer, x = trained_lora

    before = layer(x).detach()

    layer.merge()

    after = layer(x).detach()

    assert torch.allclose(
        before,
        after,
        atol=1e-5,
        rtol=1e-5,
    )


def test_unmerge_equivalence(trained_lora):
    layer, x = trained_lora

    before = layer(x).detach()

    layer.merge()
    layer.unmerge()

    restored = layer(x).detach()

    assert torch.allclose(
        before,
        restored,
        atol=1e-5,
        rtol=1e-5,
    )
