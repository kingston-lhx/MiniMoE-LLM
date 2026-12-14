import torch

from pathlib import Path

from inference import load

from lora import (
    inject_lora,
    LoRALinear,
    parameter_statistics
)

from lora_checkpoint import (
    save_adapter,
    load_adapter
)

torch.manual_seed(42)

base = "runs/moe_final_1b/best.pt"

path = Path(
    "runs/lora_checkpoint_test/adapter.pt"
)

device = "cuda"

model = load(
    base,
    device,
    precision="fp32"
)

config = {
    "target": "attention_expert",
    "rank": 8,
    "alpha": 16,
    "dropout": 0.0,
    "train_router": False
}

inject_lora(model, **config)

# 构造非零 Adapter 权重

with torch.no_grad():

    for m in model.modules():

        if isinstance(m, LoRALinear):

            m.lora_B.normal_(
                mean=0,
                std=0.001
            )

model.eval()

ids = torch.randint(
    0, 8192,
    (2, 64),
    device=device
)

with torch.no_grad():

    expected = model(ids)["logits"].clone()

count = save_adapter(
    model,
    path,
    base,
    **config
)

assert count == 3358720

print("Adapter save: PASS")
print("Adapter parameters:", count)

print(
    "Adapter size MiB:",
    path.stat().st_size / 1024**2
)

del model

torch.cuda.empty_cache()

# 从原始 Base Model 恢复

restored = load(
    base,
    device,
    precision="fp32"
)

restored_config = load_adapter(
    restored,
    path,
    base
)

assert restored_config == config

restored.eval()

with torch.no_grad():

    actual = restored(ids)["logits"]

error = (
    expected-actual
).abs().max().item()

assert torch.allclose(
    expected,
    actual,
    atol=1e-6,
    rtol=1e-6
)

print("Restored config:", restored_config)

print(
    "Parameter statistics:",
    parameter_statistics(restored)
)

print("Maximum output error:", error)

print("Adapter reload equivalence: PASS")

# 验证错误基础模型拒绝加载

try:

    load_adapter(
        restored,
        path,
        "runs/sft_full_v1/best.pt"
    )

except ValueError as e:

    assert "fingerprint mismatch" in str(e)

    print("Base model fingerprint check: PASS")

else:

    raise AssertionError(
        "Incorrect base model accepted"
    )

print("All adapter checkpoint tests passed.")
