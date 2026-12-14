import json
import numpy as np
from pathlib import Path

experiments = [
    "moe_1000",
    "moe_noaux_1000",
    "moe_aux05_1000",
    "moe_aux10_1000"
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

    routes = np.array([
        r["expert_fraction"]
        for r in logs
        if r["expert_fraction"] is not None
    ])

    late = routes[-100:]

    mean_load = late.mean(axis=0)

    mean_cv = (
        mean_load.std(axis=-1)
        / (mean_load.mean(axis=-1) + 1e-8)
    ).mean()

    step_cv = (
        late.std(axis=-1)
        / (late.mean(axis=-1) + 1e-8)
    ).mean()

    result = {
        "experiment": name,
        "steps": len(logs),
        "total_tokens": sum(r["tokens"] for r in logs),
        "final_ce": logs[-1]["ce"],
        "best_ppl": min(r["ppl"] for r in vals),
        "final_ppl": vals[-1]["ppl"],
        "late_mean_load_cv": float(mean_cv),
        "late_step_cv": float(step_cv),
        "late_min_load": float(mean_load.min()),
        "late_max_load": float(mean_load.max()),
        "low_load_frequency": float((late < 0.01).mean()),
        "median_tokens_s": float(np.median([
            r["tokens_per_sec"] for r in logs[10:]
        ])),
        "peak_mib": max(r["peak_mib"] for r in logs)
    }

    results.append(result)
    print(json.dumps(result, indent=2))

Path("runs/moe_ablation_results.json").write_text(
    json.dumps(results, indent=2)
)
