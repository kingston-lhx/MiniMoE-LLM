import torch
from inference import load, encode
from tokenizers import Tokenizer

device = "cuda"

tok = Tokenizer.from_file(
    "data/processed/pretrain_1b/tokenizer.json"
)

model = load(
    "runs/moe_final_1b/best.pt",
    device,
    precision="fp32"
)

ids = torch.tensor(
    [encode(tok, "人工智能是计算机科学的重要研究方向。")],
    device=device
)

torch.backends.cuda.matmul.allow_tf32 = False

with torch.inference_mode():
    full = model(ids, cache=False)["logits"]

    past = None
    outputs = []

    for i in range(ids.size(1)):
        result = model(
            ids[:, i:i+1],
            past=past,
            cache=True
        )

        past = result["past"]
        outputs.append(result["logits"])

    cached = torch.cat(outputs, dim=1)

    diff = (full-cached).abs()

    print("Full logits shape:", full.shape)
    print("Cached logits shape:", cached.shape)
    print("Max absolute difference:", diff.max().item())
    print("Mean absolute difference:", diff.mean().item())

    print("Top-1 agreement:", (
        full.argmax(-1) == cached.argmax(-1)
    ).float().mean().item())

    print("Allclose:", torch.allclose(
        full,
        cached,
        atol=1e-3,
        rtol=1e-3
    ))
