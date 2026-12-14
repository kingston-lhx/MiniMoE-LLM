import torch
import torch.nn.functional as F

from inference import load
from sft_dataset import SFTDataset

torch.backends.cuda.matmul.allow_tf32 = False

device = "cuda"

model = load(
    "runs/moe_final_1b/best.pt",
    device,
    precision="fp32"
)

ds = SFTDataset(
    "data/sft_raw_pilot/train.jsonl",
    "data/processed/pretrain_1b/tokenizer.json"
)

sample = next(
    s for s in ds if len(s["input_ids"]) <= 768
)

x = torch.tensor(
    [sample["input_ids"]],
    device=device
)

y = torch.tensor(
    [sample["labels"]],
    device=device
)

n = x.size(1)

mask = torch.ones_like(
    x, dtype=torch.bool
)

padding = 1024 - n

xp = F.pad(x, (0, padding), value=ds.pad)

yp = F.pad(y, (0, padding), value=-100)

mp = F.pad(mask, (0, padding), value=False)

with torch.inference_mode():

    a = model(x, y)

    b = model(
        x, y,
        attention_mask=mask
    )

    c = model(
        xp, yp,
        attention_mask=mp
    )

    diff = (
        b["logits"] - c["logits"][:, :n]
    ).abs()

    print("Original length:", n)
    print("Padded length:", xp.size(1))

    print("Maximum logits difference:",
          diff.max().item())

    assert torch.allclose(
        a["logits"], b["logits"],
        atol=1e-4, rtol=1e-4
    )

    assert torch.allclose(
        b["logits"], c["logits"][:, :n],
        atol=1e-4, rtol=1e-4
    )

    for key in ["ce", "aux", "z_loss", "loss"]:

        print(key, b[key].item(), c[key].item())

        assert torch.allclose(
            b[key], c[key],
            atol=1e-5, rtol=1e-4
        )

    for r1, r2 in zip(b["counts"], c["counts"]):

        assert torch.allclose(
            r1, r2,
            atol=1e-6
        )

    print("Expert routing consistency: PASS")

print("Padding mask forward checks passed.")

# 验证反向传播
model.train()
model.zero_grad(set_to_none=True)

with torch.autocast("cuda", dtype=torch.bfloat16):

    result = model(
        xp,
        yp,
        attention_mask=mp
    )

result["loss"].backward()

grads = [
    p.grad for p in model.parameters()
    if p.grad is not None
]

assert grads
assert all(torch.isfinite(g).all() for g in grads)

print("Backward propagation: PASS")
print("All SFT model checks passed.")
