import torch

from inference import load

from lora import (
    inject_lora,
    parameter_statistics,
    merge_lora,
    unmerge_lora,
    merge_and_unload,
    LoRALinear
)

torch.manual_seed(42)

device = "cuda"

model = load(
    "runs/moe_final_1b/best.pt",
    device,
    precision="fp32"
)

model.eval()

ids = torch.randint(
    0, 8192, (2, 32),
    device=device
)

with torch.no_grad():

    original = model(ids)["logits"].clone()

names = inject_lora(
    model,
    target="attention_expert",
    rank=8,
    alpha=16,
    dropout=0,
    train_router=False
)

model.eval()

assert len(names) == 224

stats = parameter_statistics(model)

print("Injected modules:", len(names))
print("Parameter statistics:", stats)

assert stats["trainable"] == 3358720

assert stats["frozen"] == 160473600

with torch.no_grad():

    adapted = model(ids)["logits"]

assert torch.allclose(
    original,
    adapted,
    atol=1e-6,
    rtol=1e-6
)

print("Model initialization equivalence: PASS")

# Make adapter weights nonzero.

with torch.no_grad():

    for m in model.modules():

        if isinstance(m, LoRALinear):

            m.lora_B.normal_(
                mean=0,
                std=0.001
            )

with torch.no_grad():

    before = model(ids)["logits"].clone()

merge_lora(model)

with torch.no_grad():

    after = model(ids)["logits"].clone()

error = (
    before-after
).abs().max().item()

print("Model merge max error:", error)

assert torch.allclose(
    before,
    after,
    atol=1e-3,
    rtol=1e-3
)

unmerge_lora(model)

with torch.no_grad():

    restored = model(ids)["logits"].clone()

print(
    "Unmerge max error:",
    (before-restored).abs().max().item()
)

assert torch.allclose(
    before,
    restored,
    atol=1e-3,
    rtol=1e-3
)

model = merge_and_unload(model)

assert not any(
    isinstance(m, LoRALinear)
    for m in model.modules()
)

assert sum(
    p.numel()
    for p in model.parameters()
) == 160473600

with torch.no_grad():

    unloaded = model(ids)["logits"]

assert torch.allclose(
    before,
    unloaded,
    atol=1e-3,
    rtol=1e-3
)

print("Merge and unload: PASS")
print("All MiniMoE LoRA tests passed.")
