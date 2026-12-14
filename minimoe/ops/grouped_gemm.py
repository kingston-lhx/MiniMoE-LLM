import torch
import triton
import triton.language as tl


@triton.jit
def _grouped_gemm_forward(
    X,
    W,
    Y,
    OFFSETS,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr
):

    expert = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    start = tl.load(OFFSETS + expert)
    end = tl.load(OFFSETS + expert + 1)

    m = end - start

    if pid_m * BM < m:

        rows = pid_m * BM + tl.arange(0, BM)
        cols = pid_n * BN + tl.arange(0, BN)
        ks = tl.arange(0, BK)

        acc = tl.zeros(
            (BM, BN),
            dtype=tl.float32
        )

        for block_k in range(tl.cdiv(K, BK)):

            k = block_k * BK + ks

            x_ptrs = (
                X
                + (start + rows[:, None]) * K
                + k[None, :]
            )

            w_ptrs = (
                W
                + expert * N * K
                + cols[None, :] * K
                + k[:, None]
            )

            x = tl.load(
                x_ptrs,
                mask=(
                    (rows[:, None] < m)
                    & (k[None, :] < K)
                ),
                other=0
            )

            w = tl.load(
                w_ptrs,
                mask=(
                    (k[:, None] < K)
                    & (cols[None, :] < N)
                ),
                other=0
            )

            acc += tl.dot(
                x,
                w,
                input_precision="ieee"
            )

        y_ptrs = (
            Y
            + (start + rows[:, None]) * N
            + cols[None, :]
        )

        tl.store(
            y_ptrs,
            acc,
            mask=(
                (rows[:, None] < m)
                & (cols[None, :] < N)
            )
        )


def grouped_gemm_forward(x, weight, offsets, max_rows):

    assert x.is_cuda
    assert weight.is_cuda
    assert offsets.is_cuda

    assert x.ndim == 2
    assert weight.ndim == 3
    assert offsets.ndim == 1

    experts, n, k = weight.shape

    assert x.size(1) == k
    assert offsets.numel() == experts + 1

    assert x.dtype == weight.dtype
    assert x.dtype in [
        torch.float32,
        torch.float16,
        torch.bfloat16
    ]

    x = x.contiguous()
    weight = weight.contiguous()
    offsets = offsets.contiguous()

    output = torch.empty(
        (x.size(0), n),
        device=x.device,
        dtype=x.dtype
    )

    if x.size(0) == 0:
        return output

    assert max_rows > 0

    bm = 32
    bn = 64
    bk = 32

    grid = (
        experts,
        triton.cdiv(max_rows, bm),
        triton.cdiv(n, bn)
    )

    _grouped_gemm_forward[grid](
        x,
        weight,
        output,
        offsets,
        n,
        k,
        bm,
        bn,
        bk,
        num_warps=4,
        num_stages=3
    )

    return output
