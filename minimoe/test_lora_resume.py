import argparse
import json
import torch
from pathlib import Path

parser = argparse.ArgumentParser(
    description="Verify LoRA resume consistency"
)

parser.add_argument(
    "--resumed",
    type=Path,
    default=Path("runs/lora_det_resume")
)

parser.add_argument(
    "--control",
    type=Path,
    default=Path("runs/lora_det_control")
)

parser.add_argument(
    "--steps",
    type=int,
    default=20
)

args = parser.parse_args()

a = args.resumed
b = args.control

print("Resumed run:", a)
print("Control run:", b)
print("Expected steps:", args.steps)

def read_logs(path):
    with open(path/"train.jsonl") as f:
        return [json.loads(line) for line in f]

ra = read_logs(a)
rb = read_logs(b)

assert len(ra) == len(rb) == args.steps, (
    f"Expected {args.steps} steps, "
    f"got resumed={len(ra)}, control={len(rb)}"
)

for rows in [ra, rb]:
    assert [r["step"] for r in rows] == list(
        range(1, args.steps + 1)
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
