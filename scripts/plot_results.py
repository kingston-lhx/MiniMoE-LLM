import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "svg.fonttype": "none",
})

BLUE = "#4477AA"
GREEN = "#228833"
ORANGE = "#EE7733"
GRAY = "#A0A0A0"


def save(fig, name):
    fig.tight_layout()
    for ext in ["png", "svg"]:
        fig.savefig(
            OUT / f"{name}.{ext}",
            bbox_inches="tight"
        )
    plt.close(fig)
    print(f"[PASS] {name}")


def bar_chart(labels, values, title, ylabel,
              filename, fmt="%.2f", colors=None):

    fig, ax = plt.subplots(figsize=(7.2, 4.5))

    bars = ax.bar(
        labels, values,
        color=colors or BLUE,
        width=0.55
    )

    ax.bar_label(bars, fmt=fmt, padding=5)
    ax.set_title(title, pad=16)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(values) * 1.20)
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)

    save(fig, filename)


# 1. Model architecture comparison

bar_chart(
    ["Dense\n28.32M",
     "Active-matched Dense\n47.19M",
     "MoE\n160.47M"],
    [26.2567, 24.1912, 21.0513],
    "Pretraining Architecture Comparison",
    "Test Perplexity (lower is better)",
    "architecture_comparison",
    colors=[GRAY, BLUE, GREEN]
)


# 2. Full SFT and LoRA performance

labels = [
    "Base Model",
    "Full SFT",
    "Attention R8",
    "Attention R16",
    "Attn + Expert R8",
    "Attn + Expert R16",
    "Attn + Expert + Router R16",
]

values = [
    20.4190, 6.6027,
    9.3746, 9.0323,
    7.7902, 7.5274, 7.5196
]

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.barh(
    labels, values,
    color=[GRAY, GREEN] + [BLUE] * 5
)

ax.bar_label(bars, fmt="%.3f", padding=5)
ax.invert_yaxis()
ax.set_xlim(0, 24)
ax.set_xlabel("SFT Test Perplexity (lower is better)")
ax.set_title("Full SFT and LoRA Comparison", pad=14)
ax.grid(axis="x", alpha=0.18)
ax.set_axisbelow(True)

save(fig, "sft_lora_comparison")


# 3. LoRA parameter-efficiency tradeoff

params = [
    0.212992, 0.425984,
    3.358720, 6.717440,
    6.750208, 160.473600
]

ppl = [
    9.3746, 9.0323,
    7.7902, 7.5274,
    7.5196, 6.6027
]

labels = [
    "Attention R8",
    "Attention R16",
    "Attn + Expert R8",
    "Attn + Expert R16",
    "+ Router R16",
    "Full SFT"
]

offsets = [
    (8, 8), (8, -15),
    (-60, 14), (-10, 22),
    (10, -20), (-65, 12)
]

fig, ax = plt.subplots(figsize=(8.5, 4.8))

for i, (x, y, label) in enumerate(
    zip(params, ppl, labels)
):
    ax.scatter(
        x, y, s=65,
        color=GREEN if i == 5 else BLUE
    )
    ax.annotate(
        label, (x, y),
        xytext=offsets[i],
        textcoords="offset points",
        fontsize=9
    )

ax.set_xscale("log")
ax.set_xlabel("Trainable Parameters (millions, log scale)")
ax.set_ylabel("SFT Test Perplexity")
ax.set_title("Parameter Efficiency of LoRA")
ax.set_ylim(6.1, 10.1)
ax.grid(alpha=0.18)

save(fig, "lora_tradeoff")


# 4. MoE backend throughput

bar_chart(
    ["Loop", "Batched", "Grouped GEMM"],
    [15724.58, 42133.21, 56936.97],
    "MoE Training Backend Throughput",
    "Tokens / second",
    "backend_throughput",
    fmt="%.0f",
    colors=[GRAY, BLUE, GREEN]
)


# 5. Full training throughput

bar_chart(
    ["Loop", "Grouped GEMM"],
    [15475.76, 54943.80],
    "Full LoRA Training Throughput (2308 Steps)",
    "Tokens / second",
    "full_training_throughput",
    fmt="%.0f",
    colors=[GRAY, GREEN]
)


# 6. Full training elapsed time

bar_chart(
    ["Loop", "Grouped GEMM"],
    [48.85, 13.76],
    "Cumulative Training Time",
    "Minutes (training steps only)",
    "training_efficiency",
    colors=[GRAY, GREEN]
)


# 7. Peak memory

bar_chart(
    ["Loop", "Grouped GEMM"],
    [5038.84, 5185.28],
    "Peak GPU Memory During Full Training",
    "Peak GPU Memory (MiB)",
    "training_memory",
    colors=[GRAY, GREEN]
)


# 8. Final model quality after backend optimization

metrics = ["Validation", "SFT Test", "Pretrain Test"]

loop = [7.284342, 7.789733, 23.610590]
grouped = [7.284144, 7.791091, 23.612373]

x = np.arange(len(metrics))

fig, ax = plt.subplots(figsize=(8, 4.8))

a = ax.bar(
    x - 0.19, loop, 0.38,
    label="Loop", color=GRAY
)

b = ax.bar(
    x + 0.19, grouped, 0.38,
    label="Grouped GEMM", color=GREEN
)

ax.bar_label(a, fmt="%.4f", padding=4, fontsize=9)
ax.bar_label(b, fmt="%.4f", padding=4, fontsize=9)
ax.set_xticks(x, metrics)
ax.set_ylabel("Perplexity")
ax.set_title("Final Model Quality After Backend Optimization")
ax.set_ylim(0, 30)
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.18)
ax.set_axisbelow(True)

save(fig, "backend_model_quality")


# 9. FP32 router numerical stability

bar_chart(
    ["BF16 Router", "FP32 Router"],
    [0.173856, 0.085296],
    "Router Numerical Stability",
    "Parameter Update Relative L2 Error",
    "router_stability",
    fmt="%.4f",
    colors=[ORANGE, GREEN]
)


# 10. Profiler analysis

metrics = [
    "CPU Time",
    "Backward CPU Time",
    "CUDA Kernel Launches"
]

reductions = [
    (1 - 2.521 / 8.964) * 100,
    (1 - 0.934 / 3.494) * 100,
    (1 - 36074 / 94734) * 100
]

bar_chart(
    metrics,
    reductions,
    "Grouped GEMM Profiler Analysis",
    "Reduction (%)",
    "profiler_analysis",
    fmt="%.1f%%",
    colors=[BLUE, GREEN, ORANGE]
)

print(f"\nAll figures saved to: {OUT}")
