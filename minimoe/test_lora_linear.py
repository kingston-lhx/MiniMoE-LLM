import torch
import torch.nn as nn

from lora import LoRALinear

torch.manual_seed(42)

base = nn.Linear(512, 1536, bias=False)

x = torch.randn(2, 16, 512)

original = base(x).detach().clone()

original_weight = base.weight.detach().clone()

layer = LoRALinear(
    base,
    rank=8,
    alpha=16,
    dropout=0
)

# 1. Initialization equivalence

actual = layer(x)

assert torch.equal(original, actual)

print("Initialization equivalence: PASS")

# 2. Parameter count

trainable = sum(
    p.numel()
    for p in layer.parameters()
    if p.requires_grad
)

assert trainable == 8*(512+1536)

print("Trainable parameters:", trainable)

# 3. Parameter freezing

assert not base.weight.requires_grad

assert layer.lora_A.requires_grad
assert layer.lora_B.requires_grad

print("Parameter freezing: PASS")

# 4. Gradient propagation

optimizer = torch.optim.AdamW(
    [layer.lora_A, layer.lora_B],
    lr=1e-3,
    weight_decay=0
)

loss = layer(x).square().mean()

loss.backward()

assert base.weight.grad is None

assert layer.lora_A.grad is not None
assert layer.lora_B.grad is not None

assert layer.lora_A.grad.abs().sum() == 0
assert layer.lora_B.grad.abs().sum() > 0

print("Initial gradient propagation: PASS")

optimizer.step()
optimizer.zero_grad()

assert torch.equal(
    original_weight,
    base.weight
)

# A receives gradients after B becomes nonzero.

loss = layer(x).square().mean()

loss.backward()

assert layer.lora_A.grad.abs().sum() > 0

print("Second-step A gradient: PASS")
print("Frozen weights unchanged: PASS")

# 5. Merge equivalence

layer.eval()

before = layer(x).detach()

layer.merge()

after = layer(x).detach()

diff = (before-after).abs().max().item()

assert torch.allclose(
    before,
    after,
    atol=1e-5,
    rtol=1e-5
)

print("Merge max error:", diff)

# 6. Unmerge equivalence

layer.unmerge()

restored = layer(x).detach()

assert torch.allclose(
    before,
    restored,
    atol=1e-5,
    rtol=1e-5
)

print("Unmerge equivalence: PASS")

print("All LoRALinear tests passed.")
