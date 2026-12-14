import json
import numpy as np

path = "runs/moe_1000/train.jsonl"

with open(path) as f:
    logs = [json.loads(line) for line in f]

routes = np.array([
    r["expert_fraction"]
    for r in logs
    if r["expert_fraction"] is not None
])

print("Routing shape:", routes.shape)

# 分别统计训练前期、中期和后期
for name, data in [
    ("Early", routes[:100]),
    ("Middle", routes[450:550]),
    ("Late", routes[-100:])
]:
    mean_load = data.mean(axis=0)

    cv = mean_load.std(axis=-1) / (
        mean_load.mean(axis=-1) + 1e-8
    )

    print(f"\n===== {name} =====")

    for i, layer in enumerate(mean_load):
        print(
            f"Layer {i+1}:",
            np.round(layer * 100, 2),
            f"CV={cv[i]:.4f}"
        )

    print("Mean CV:", cv.mean())
    print("Minimum load:", mean_load.min())
    print("Maximum load:", mean_load.max())
    print("Experts below 1%:", (mean_load < 0.01).sum())

print("\n===== Performance =====")

speed = np.array([
    r["tokens_per_sec"] for r in logs[10:]
])

print("Median Tokens/s:", np.median(speed))
print("Mean Tokens/s:", speed.mean())
print("Peak MiB:", max(r["peak_mib"] for r in logs))
print("Total Tokens:", sum(r["tokens"] for r in logs))
