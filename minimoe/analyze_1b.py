import json
import numpy as np
from pathlib import Path

runs = {
    "Dense": "runs/dense_1b",
    "Dense-Active": "runs/dense_active_1b",
    "MoE": "runs/moe_final_1b"
}

for name, path in runs.items():
    p = Path(path)

    logs = [
        json.loads(x)
        for x in (p/"train.jsonl").read_text().splitlines()
    ]

    vals = [
        json.loads(x)
        for x in (p/"val.jsonl").read_text().splitlines()
    ]

    assert len(logs) == 30518
    assert [r["step"] for r in logs] == list(range(1, 30519))

    stable = logs[100:]
    speed = np.array([
        x["tokens_per_sec"] for x in stable
    ])

    print("\n" + "="*60)
    print("Model:", name)
    print("Steps:", len(logs))
    print("Total tokens:", sum(x["tokens"] for x in logs))
    print("Final val loss:", vals[-1]["val_loss"])
    print("Final PPL:", vals[-1]["ppl"])
    print("Best PPL:", min(x["ppl"] for x in vals))
    print("Median tokens/s:", np.median(speed))
    print("P10 tokens/s:", np.percentile(speed, 10))
    print("P90 tokens/s:", np.percentile(speed, 90))

    print("Peak memory MiB:", max(
        x["peak_mib"] for x in logs
    ))

    seconds = sum(
        x["tokens"]/x["tokens_per_sec"]
        for x in logs
    )

    print("Training step hours:", seconds/3600)

    if name == "MoE":
        route = np.array([
            x["expert_fraction"]
            for x in logs[-1000:]
        ])

        avg = route.mean(axis=0)
        layer_cv = avg.std(axis=-1)/(
            avg.mean(axis=-1)+1e-12
        )

        step_cv = route.std(axis=-1)/(
            route.mean(axis=-1)+1e-12
        )

        print("Routing shape:", route.shape)
        print("Mean expert load by layer:")
        print(np.round(avg, 4))

        print("Layer CV:", np.round(layer_cv, 6))
        print("Mean load CV:", layer_cv.mean())
        print("Mean step CV:", step_cv.mean())
        print("Minimum average expert load:", avg.min())
        print("Maximum average expert load:", avg.max())

        print("Low-load frequency (<1%):",
              (route < 0.01).mean())

        print("Mean auxiliary loss:", np.mean([
            x["aux"] for x in logs[-1000:]
        ]))

        print("Mean router z-loss:", np.mean([
            x["z_loss"] for x in logs[-1000:]
        ]))
