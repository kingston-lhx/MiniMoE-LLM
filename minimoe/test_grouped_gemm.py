import json
import torch

from grouped_gemm import grouped_gemm_forward


def reference(x, weight, counts):

    outputs = []
    start = 0

    for i, count in enumerate(counts):

        end = start + count

        outputs.append(
            x[start:end] @ weight[i].T
        )

        start = end

    return torch.cat(outputs, dim=0)


@torch.inference_mode()
def test(counts, k, n, dtype):

    torch.manual_seed(42)

    experts = len(counts)
    total = sum(counts)

    x = torch.randn(
        total, k,
        device="cuda",
        dtype=dtype
    )

    weight = (
        torch.randn(
            experts, n, k,
            device="cuda",
            dtype=dtype
        ) / k**0.5
    )

    offsets = torch.tensor(
        [0] + counts,
        device="cuda",
        dtype=torch.int64
    ).cumsum(0)

    expected = reference(
        x, weight, counts
    )

    actual = grouped_gemm_forward(
        x,
        weight,
        offsets,
        max(counts)
    )

    torch.cuda.synchronize()

    diff = (
        expected.float()
        - actual.float()
    ).abs()

    max_error = diff.max().item()
    mean_error = diff.mean().item()

    relative_l2 = (
        torch.linalg.vector_norm(diff)
        / torch.linalg.vector_norm(
            expected.float()
        ).clamp_min(1e-12)
    ).item()

    assert torch.isfinite(actual).all()

    tolerance = {
        torch.float32: 1e-5,
        torch.float16: 2e-3,
        torch.bfloat16: 1e-2
    }[dtype]

    assert relative_l2 < tolerance, (
        counts, k, n, dtype, relative_l2
    )

    print(json.dumps({
        "dtype": str(dtype),
        "counts": counts,
        "input_dim": k,
        "output_dim": n,
        "total_tokens": total,
        "max_error": max_error,
        "mean_error": mean_error,
        "relative_l2": relative_l2,
        "status": "PASS"
    }), flush=True)


def main():

    distributions = [
        [1, 0, 0, 1, 0, 0, 0, 0],
        [33, 17, 65, 9, 0, 3, 31, 7],
        [128] * 8,
        [1024, 512, 128, 64, 32, 16, 8, 4]
    ]

    shapes = [
        (512, 1536),
        (1536, 512),
        (512, 8),
        (8, 1536),
        (512, 16),
        (16, 1536)
    ]

    for dtype in [
        torch.float32,
        torch.float16,
        torch.bfloat16
    ]:

        for counts in distributions:

            for k, n in shapes:

                test(counts, k, n, dtype)

    print("Grouped GEMM Forward: ALL PASS")


if __name__ == "__main__":
    main()
