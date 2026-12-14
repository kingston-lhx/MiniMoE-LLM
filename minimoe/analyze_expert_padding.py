import json
import statistics
from pathlib import Path

path = Path(
    "results/profiling/"
    "attention_expert_sdpa_batched/steps.json"
)

records = json.loads(path.read_text())

ratios = []
layer_ratios = {}

for r in records:

    for layer, distribution in enumerate(
        r["expert_fraction"]
    ):

        experts = len(distribution)

        utilization = (
            sum(distribution)
            / (experts * max(distribution))
        )

        padding = 1 - utilization

        ratios.append(padding)

        layer_ratios.setdefault(
            layer, []
        ).append(padding)

print("===== Estimated Expert Padding =====")

mean_padding = statistics.mean(ratios)

print("Samples:", len(ratios))
print("Mean padding ratio:", mean_padding)
print("Mean utilization:", 1-mean_padding)
print("Min padding ratio:", min(ratios))
print("Max padding ratio:", max(ratios))
print("Median padding ratio:", statistics.median(ratios))

print("\n===== Layer Statistics =====")

for layer, values in layer_ratios.items():

    p = statistics.mean(values)

    print(
        f"Layer {layer}: "
        f"padding={p:.2%}, "
        f"utilization={1-p:.2%}"
    )
