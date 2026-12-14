import json
import torch
from pathlib import Path

a = Path("runs/lora_expert_r8")
b = Path("runs/lora_resume_control")

def read_logs(path):
    with open(path/"train.jsonl") as f:
        return [json.loads(line) for line in f]

ra = read_logs(a)
rb = read_logs(b)

assert len(ra) == len(rb) == 30

for rows in [ra, rb]:
    assert [r["step"] for r in rows] == list(
        range(1, 31)
    )

for x, y in zip(ra, rb):

    for key in [
        "step", "epoch", "batch_cursor",
        "lr", "valid_tokens",
        "supervised_tokens", "cumulative_tokens"
    ]:
        assert x[key] == y[key], (x["step"], key)

print("Data cursor and LR consistency: PASS")

loss_diff = max(
    abs(x["ce"]-y["ce"])
    for x,y in zip(ra,rb)
)

print("Maximum CE difference:", loss_diff)

wa = torch.load(
    a/"final_adapter.pt",
    map_location="cpu",
    weights_only=True
)["adapter"]

wb = torch.load(
    b/"final_adapter.pt",
    map_location="cpu",
    weights_only=True
)["adapter"]

assert set(wa) == set(wb)

exact = 0
close = 0
max_error = 0

for name in wa:

    x = wa[name]
    y = wb[name]

    exact += int(torch.equal(x,y))

    close += int(torch.allclose(
        x,y,atol=1e-5,rtol=1e-4
    ))

    max_error = max(
        max_error,
        (x-y).abs().max().item()
    )

print("Total adapter tensors:", len(wa))
print("Bitwise identical tensors:", exact)
print("Numerically close tensors:", close)
print("Maximum parameter error:", max_error)

if exact == len(wa) and loss_diff == 0:
    print("Exact resume equivalence: PASS")
elif close == len(wa) and loss_diff < 1e-3:
    print("Numerical resume equivalence: PASS")
else:
    raise RuntimeError("Resume consistency check failed")
