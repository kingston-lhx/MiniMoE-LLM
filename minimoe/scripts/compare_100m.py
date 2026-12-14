import json
import numpy as np
from pathlib import Path

experiments = [
    "dense_100m",
    "dense_active_100m",
    "moe_final_100m"
]

results = []

for name in experiments:
    path = Path("runs") / name

    logs = [
        json.loads(l)
        for l in (path / "train.jsonl").read_text().splitlines()
    ]

    vals = [
        json.loads(l)
        for l in (path / "val.jsonl").read_text().splitlines()
    ]

    assert len(logs) == 3052
    assert logs[-1]["step"] == 3052

    result = {
        "experiment": name,
        "steps": len(logs),
        "total_tokens": sum(r["tokens"] for r in logs),
        "final_ce": logs[-1]["ce"],
        "best_ppl": min(r["ppl"] for r in vals),
        "final_ppl": vals[-1]["ppl"],
        "median_tokens_s": float(np.median([
            r["tokens_per_sec"] for r in logs[10:]
        ])),
        "train_step_seconds": sum(
            r["tokens"] / r["tokens_per_sec"]
            for r in logs
        ),
        "peak_mib": max(r["peak_mib"] for r in logs)
    }

    routes = np.array([
        r["expert_fraction"]
        for r in logs
        if r["expert_fraction"] is not None
    ])

    if routes.size:
        for phase, data in [
            ("early", routes[:100]),
            ("middle", routes[1476:1576]),
            ("late", routes[-100:])
        ]:
            load = data.mean(axis=0)

            cv = (
                load.std(axis=-1)
                / (load.mean(axis=-1) + 1e-8)
            ).mean()

            result[f"{phase}_cv"] = float(cv)
            result[f"{phase}_min_load"] = float(load.min())
            result[f"{phase}_max_load"] = float(load.max())
            result[f"{phase}_low_load_frequency"] = float(
                (data < 0.01).mean()
            )

    results.append(result)
    print(json.dumps(result, indent=2))

Path("runs/results_100m.json").write_text(
    json.dumps(results, indent=2)
)
