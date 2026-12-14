import json
import argparse
import numpy as np
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--steps", type=int, required=True)
p.add_argument("--supervised", type=int, required=True)
a = p.parse_args()

root = Path(a.run)

train = [
    json.loads(line)
    for line in (root/"train.jsonl").read_text().splitlines()
]

val = [
    json.loads(line)
    for line in (root/"val.jsonl").read_text().splitlines()
]

assert len(train) == a.steps

assert [r["step"] for r in train] == list(
    range(1, a.steps+1)
)

assert train[-1]["cumulative_tokens"] == a.supervised

for key in ["ce", "loss", "aux", "z_loss", "grad_norm"]:
    assert all(np.isfinite(r[key]) for r in train)

best = min(val, key=lambda r: r["val_loss"])

allocated = sum(r["allocated_tokens"] for r in train)
valid = sum(r["valid_tokens"] for r in train)

routes = np.asarray([
    r["expert_fraction"] for r in train
])

weights = np.asarray([
    r["valid_tokens"] for r in train
])

mean_route = np.average(
    routes, axis=0, weights=weights
)

layer_cv = (
    mean_route.std(axis=-1)
    / mean_route.mean(axis=-1)
)

step_cv = (
    routes.std(axis=-1)
    / routes.mean(axis=-1)
)

speed = np.asarray([
    r["tokens_per_sec"] for r in train
])

result = {
    "completed_steps": len(train),
    "supervised_tokens": train[-1]["cumulative_tokens"],
    "valid_input_tokens": valid,

    "base_val_loss": val[0]["val_loss"],
    "base_ppl": val[0]["ppl"],

    "final_val_loss": val[-1]["val_loss"],
    "final_ppl": val[-1]["ppl"],

    "best_step": best["step"],
    "best_val_loss": best["val_loss"],
    "best_ppl": best["ppl"],

    "ppl_reduction_percent":
        100*(1-best["ppl"]/val[0]["ppl"]),

    "median_tokens_per_sec": float(np.median(speed)),
    "p10_tokens_per_sec": float(np.percentile(speed,10)),
    "p90_tokens_per_sec": float(np.percentile(speed,90)),

    "peak_mib": max(r["peak_mib"] for r in train),

    "padding_ratio": 1-valid/allocated,
    "token_utilization": valid/allocated,

    "mean_expert_load_cv": float(layer_cv.mean()),
    "mean_step_expert_cv": float(step_cv.mean()),
    "layer_expert_cv": layer_cv.tolist(),

    "min_expert_fraction": float(mean_route.min()),
    "max_expert_fraction": float(mean_route.max()),

    "expert_fraction_below_1pct":
        float((routes < 0.01).mean()),

    "mean_expert_distribution": mean_route.tolist()
}

(root/"summary.json").write_text(
    json.dumps(result, indent=2)
)

print(json.dumps(result, indent=2))
print("All SFT training checks passed.")
