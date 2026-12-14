import json
import time
from pathlib import Path

import torch

from moe_dispatch import sorted_dispatch


def loop_dispatch(x, idx, weights, experts):

    outputs = []

    for i in range(experts):

        r, j = torch.where(idx == i)

        outputs.append((
            x.index_select(0, r),
            r,
            weights[r, j]
        ))

    return outputs


def measure(fn, warmup=30, iterations=200):

    for _ in range(warmup):
        fn()

    torch.cuda.synchronize()

    start = time.perf_counter()

    for _ in range(iterations):
        fn()

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    return elapsed / iterations * 1000


@torch.inference_mode()
def benchmark(n, d, e, k, distribution):

    torch.manual_seed(42)

    x = torch.randn(
        n, d,
        device="cuda",
        dtype=torch.bfloat16
    )

    logits = torch.randn(
        n, e,
        device="cuda"
    )

    if distribution == "imbalanced":

        logits[:, 0] += 2.0
        logits[:, 1] += 1.0

    p = logits.softmax(-1)
    w, idx = p.topk(k, dim=-1)

    if k > 1:
        w = w / w.sum(-1, keepdim=True)

    counts = torch.bincount(
        idx.flatten(),
        minlength=e
    )

    utilization = (
        counts.sum().item()
        / (e * counts.max().item())
    )

    loop_ms = measure(
        lambda: loop_dispatch(x, idx, w, e)
    )

    sorted_ms = measure(
        lambda: sorted_dispatch(x, idx, w, e)
    )

    result = {
        "tokens": n,
        "dimension": d,
        "experts": e,
        "top_k": k,
        "distribution": distribution,
        "expert_counts": counts.cpu().tolist(),
        "padding_ratio": 1-utilization,
        "loop_ms": loop_ms,
        "sorted_ms": sorted_ms,
        "speedup": loop_ms/sorted_ms,
        "latency_reduction_percent":
            (1-sorted_ms/loop_ms)*100
    }

    print(json.dumps(result), flush=True)

    return result


def main():

    results = []

    for distribution in [
        "balanced",
        "imbalanced"
    ]:

        for n in [
            1, 32, 128, 512,
            1024, 2048, 4096, 8192
        ]:

            results.append(
                benchmark(
                    n=n,
                    d=512,
                    e=8,
                    k=2,
                    distribution=distribution
                )
            )

    out = Path("results/profiling")
    out.mkdir(parents=True, exist_ok=True)

    (out/"dispatch_benchmark.json").write_text(
        json.dumps(results, indent=2)
    )

    print("\n===== Dispatch Benchmark =====")

    print(
        f"{'Distribution':<14}"
        f"{'Tokens':>8}"
        f"{'Loop ms':>12}"
        f"{'Sorted ms':>12}"
        f"{'Speedup':>12}"
        f"{'Padding':>12}"
    )

    for r in results:

        print(
            f"{r['distribution']:<14}"
            f"{r['tokens']:>8}"
            f"{r['loop_ms']:>12.4f}"
            f"{r['sorted_ms']:>12.4f}"
            f"{r['speedup']:>11.3f}x"
            f"{r['padding_ratio']:>11.2%}"
        )


if __name__ == "__main__":
    main()
