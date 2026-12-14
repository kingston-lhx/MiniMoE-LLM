import json
import numpy as np
from pathlib import Path

experiments = [
    "moe_noz_1000",
    "moe_1000",
    "moe_z005_1000",
    "moe_z01_1000"
]

results = []

for name in experiments:
    path = Path("runs") / name

    if not (path / "val.jsonl").exists():
        continue

    logs = [
        json.loads(l)
        for l in (path / "train.jsonl").read_text().splitlines()
    ]

    vals = [
        json.loads(l)
        for l in (path / "val.jsonl").read_text().splitlines()
    ]

    z = np.array([r["z_loss"] for r in logs])
    ce = np.array([r["ce"] for r in logs])

    routes = np.array([
        r["expert_fraction"] for r in logs
    ])

    late = routes[-100:]

    cv = (
        late.std(axis=-1) /
        (late.mean(axis=-1) + 1e-8)
    ).mean()

    result = {
        "experiment": name,
        "steps": len(logs),
        "total_tokens": sum(r["tokens"] for r in logs),
        "final_ce": float(ce[-1]),
        "final_ppl": vals[-1]["ppl"],
        "best_ppl": min(r["ppl"] for r in vals),
        "early_z_loss": float(z[:100].mean()),
        "late_z_loss": float(z[-100:].mean()),
        "max_z_loss": float(z.max()),
        "late_z_std": float(z[-100:].std()),
        "late_step_cv": float(cv),
        "nonfinite_steps": int(
            (~np.isfinite(ce) | ~np.isfinite(z)).sum()
        ),
        "median_tokens_s": float(np.median([
            r["tokens_per_sec"] for r in logs[10:]
        ])),
        "peak_mib": max(r["peak_mib"] for r in logs)
    }

    results.append(result)
    print(json.dumps(result, indent=2))

Path("runs/zloss_ablation_results.json").write_text(
    json.dumps(results, indent=2)
)
