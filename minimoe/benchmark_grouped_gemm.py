import json
import time
import statistics

from pathlib import Path

import torch
import torch.nn.functional as F

from grouped_gemm import grouped_gemm_forward


def loop_gemm(x, weight, counts):

    outputs = []
    start = 0

    for i, count in enumerate(counts):

        end = start + count

        outputs.append(
            x[start:end] @ weight[i].T
        )

        start = end

    return torch.cat(outputs, dim=0)


def batched_gemm(x, weight, counts):

    max_rows = max(counts)

    inputs = []
    start = 0

    for count in counts:

        end = start + count

        inputs.append(
            F.pad(
                x[start:end],
                (0, 0, 0, max_rows-count)
            )
        )

        start = end

    packed = torch.stack(inputs)

    output = torch.bmm(
        packed,
        weight.transpose(1, 2)
    )

    return torch.cat([
        output[i, :count]
        for i, count in enumerate(counts)
    ], dim=0)


def measure(fn, warmup=20, iterations=50, repeats=3):

    for _ in range(warmup):
        fn()

    torch.cuda.synchronize()

    results = []

    for _ in range(repeats):

        torch.cuda.synchronize()

        start = time.perf_counter()

        for _ in range(iterations):
            fn()

        torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        results.append(
            elapsed / iterations * 1000
        )

    return statistics.median(results)


@torch.inference_mode()
def benchmark(name, counts, k, n):

    torch.manual_seed(42)

    total = sum(counts)
    experts = len(counts)

    x = torch.randn(
        total, k,
        device="cuda",
        dtype=torch.bfloat16
    )

    weight = torch.randn(
        experts, n, k,
        device="cuda",
        dtype=torch.bfloat16
    ) / k**0.5

    offsets = torch.tensor(
        [0] + counts,
        device="cuda",
        dtype=torch.int64
    ).cumsum(0)

    max_rows = max(counts)

    functions = {
        "loop": lambda: loop_gemm(
            x, weight, counts
        ),

        "batched": lambda: batched_gemm(
            x, weight, counts
        ),

        "grouped": lambda: grouped_gemm_forward(
            x, weight, offsets, max_rows
        )
    }

    reference = functions["loop"]()

    for backend, fn in functions.items():

        output = fn()

        error = (
            torch.linalg.vector_norm(
                output.float()-reference.float()
            )
            / torch.linalg.vector_norm(
                reference.float()
            ).clamp_min(1e-12)
        ).item()

        assert torch.isfinite(output).all()
        assert error < 1e-2, (backend, error)

    latency = {
        backend: measure(fn)
        for backend, fn in functions.items()
    }

    effective_flops = 2 * total * k * n

    result = {
        "distribution": name,
        "counts": counts,
        "total_tokens": total,
        "input_dim": k,
        "output_dim": n,

        "padding_ratio": (
            1-total/(experts*max_rows)
        ),

        "loop_ms": latency["loop"],
        "batched_ms": latency["batched"],
        "grouped_ms": latency["grouped"],

        "grouped_vs_loop":
            latency["loop"]/latency["grouped"],

        "grouped_vs_batched":
            latency["batched"]/latency["grouped"],

        "effective_tflops": {
            backend: effective_flops / (ms*1e9)
            for backend, ms in latency.items()
        }
    }

    print(json.dumps(result), flush=True)

    return result


def main():

    distributions = {
        "decode": [1, 0, 0, 1, 0, 0, 0, 0],

        "small": [33, 17, 65, 9, 0, 3, 31, 7],

        "balanced": [1024]*8,

        "imbalanced": [
            4096, 2048, 1024, 512,
            256, 128, 64, 64
        ],

        "large_balanced": [2048]*8,

        "large_imbalanced": [
            8192, 4096, 2048, 1024,
            512, 256, 128, 128
        ]
    }

    shapes = [
        (512, 1536),
        (1536, 512),
        (512, 8),
        (8, 1536),
        (512, 16),
        (16, 1536)
    ]

    results = []

    for name, counts in distributions.items():

        for k, n in shapes:

            results.append(
                benchmark(name, counts, k, n)
            )

    out = Path("results/profiling")
    out.mkdir(parents=True, exist_ok=True)

    (out/"grouped_gemm_benchmark.json").write_text(
        json.dumps(results, indent=2)
    )

    print("\n===== Grouped GEMM Benchmark =====")

    print(
        f"{'Distribution':<20}"
        f"{'K':>6}"
        f"{'N':>6}"
        f"{'Loop ms':>12}"
        f"{'Batched ms':>12}"
        f"{'Grouped ms':>12}"
        f"{'vs Loop':>10}"
        f"{'vs BMM':>10}"
    )

    for r in results:

        print(
            f"{r['distribution']:<20}"
            f"{r['input_dim']:>6}"
            f"{r['output_dim']:>6}"
            f"{r['loop_ms']:>12.4f}"
            f"{r['batched_ms']:>12.4f}"
            f"{r['grouped_ms']:>12.4f}"
            f"{r['grouped_vs_loop']:>9.3f}x"
            f"{r['grouped_vs_batched']:>9.3f}x"
        )


if __name__ == "__main__":
    main()
