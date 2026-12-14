import torch
import triton
import triton.language as tl

from minimoe.ops.grouped_gemm import grouped_gemm_forward


@triton.jit
def _grouped_weight_backward(
    X,
    DY,
    DW,
    OFFSETS,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BM: tl.constexpr
):

    expert = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)

    start = tl.load(OFFSETS + expert)
    end = tl.load(OFFSETS + expert + 1)

    m = end - start

    ns = pid_n * BN + tl.arange(0, BN)
    ks = pid_k * BK + tl.arange(0, BK)
    ms = tl.arange(0, BM)

    acc = tl.zeros(
        (BN, BK),
        dtype=tl.float32
    )

    for block_m in range(tl.cdiv(m, BM)):

        rows = block_m * BM + ms

        dy = tl.load(
            DY
            + (start + rows[None, :]) * N
            + ns[:, None],
            mask=(
                (ns[:, None] < N)
                & (rows[None, :] < m)
            ),
            other=0
        )

        x = tl.load(
            X
            + (start + rows[:, None]) * K
            + ks[None, :],
            mask=(
                (rows[:, None] < m)
                & (ks[None, :] < K)
            ),
            other=0
        )

        acc += tl.dot(
            dy,
            x,
            input_precision="ieee"
        )

    tl.store(
        DW
        + expert * N * K
        + ns[:, None] * K
        + ks[None, :],
        acc,
        mask=(
            (ns[:, None] < N)
            & (ks[None, :] < K)
        )
    )


def grouped_weight_backward(
    x,
    dy,
    offsets,
    experts
):

    x = x.contiguous()
    dy = dy.contiguous()
    offsets = offsets.contiguous()

    k = x.size(1)
    n = dy.size(1)

    dw = torch.empty(
        (experts, n, k),
        device=x.device,
        dtype=x.dtype
    )

    bn = 32
    bk = 64
    bm = 32

    grid = (
        experts,
        triton.cdiv(n, bn),
        triton.cdiv(k, bk)
    )

    _grouped_weight_backward[grid](
        x,
        dy,
        dw,
        offsets,
        n,
        k,
        bn,
        bk,
        bm,
        num_warps=4,
        num_stages=3
    )

    return dw


class GroupedGEMMFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, weight, offsets, max_rows):

        ctx.save_for_backward(
            x, weight, offsets
        )

        ctx.max_rows = max_rows

        return grouped_gemm_forward(
            x, weight, offsets, max_rows
        )

    @staticmethod
    def backward(ctx, dy):

        x, weight, offsets = ctx.saved_tensors

        dy = dy.contiguous()

        dx = None
        dw = None

        if ctx.needs_input_grad[0]:

            dx = grouped_gemm_forward(
                dy,
                weight.transpose(1, 2).contiguous(),
                offsets,
                ctx.max_rows
            )

        if ctx.needs_input_grad[1]:

            dw = grouped_weight_backward(
                x,
                dy,
                offsets,
                weight.size(0)
            )

        return dx, dw, None, None


def grouped_gemm(x, weight, offsets, max_rows):

    if torch.is_autocast_enabled():

        dtype = torch.get_autocast_gpu_dtype()

        x = x.to(dtype)
        weight = weight.to(dtype)

    return GroupedGEMMFunction.apply(
        x,
        weight,
        offsets,
        max_rows
    )
