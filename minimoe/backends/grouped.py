from types import MethodType

import torch
import torch.nn as nn
import torch.nn.functional as F

from minimoe.models.transformer import MoE
from minimoe.peft.lora import LoRALinear

from minimoe.ops.dispatch import sorted_dispatch

from minimoe.ops.grouped_gemm_backward import grouped_gemm


def grouped_linear(x, modules, offsets, max_rows):

    first = modules[0]

    if isinstance(first, LoRALinear):

        assert all(
            isinstance(m, LoRALinear)
            and not m.merged
            and m.dropout.p == 0.0
            and m.scaling == first.scaling
            for m in modules
        )

        weight = torch.stack([
            m.base.weight for m in modules
        ])

        a = torch.stack([
            m.lora_A for m in modules
        ])

        b = torch.stack([
            m.lora_B for m in modules
        ])

        result = grouped_gemm(
            x, weight, offsets, max_rows
        )

        delta = grouped_gemm(
            x, a, offsets, max_rows
        )

        delta = grouped_gemm(
            delta, b, offsets, max_rows
        )

        return result + delta * first.scaling

    assert all(
        isinstance(m, nn.Linear)
        and m.bias is None
        for m in modules
    )

    weight = torch.stack([
        m.weight for m in modules
    ])

    return grouped_gemm(
        x, weight, offsets, max_rows
    )


def grouped_expert_ffn(
    x, experts, offsets, max_rows
):

    gate = grouped_linear(
        x,
        [e.g for e in experts],
        offsets,
        max_rows
    )

    up = grouped_linear(
        x,
        [e.u for e in experts],
        offsets,
        max_rows
    )

    hidden = F.silu(gate) * up

    return grouped_linear(
        hidden,
        [e.o for e in experts],
        offsets,
        max_rows
    )


def grouped_moe_forward(
    self, x, attention_mask=None
):

    flat = x.reshape(-1, x.size(-1))

    valid_indices = None

    if attention_mask is not None:

        assert attention_mask.shape == x.shape[:2]

        valid_indices = torch.where(
            attention_mask.reshape(-1).bool()
        )[0]

        z = flat.index_select(
            0, valid_indices
        )

    else:
        z = flat

    num_tokens = z.size(0)
    num_experts = len(self.experts)

    if num_tokens == 0:

        zero = x.new_zeros(())

        counts = torch.zeros(
            num_experts,
            device=x.device,
            dtype=torch.float32
        )

        return torch.zeros_like(x), zero, zero, counts

    router_logits = self.router(z).float()

    p = router_logits.softmax(-1)

    w, idx = p.topk(self.k, -1)

    if self.k > 1:
        w = w / w.sum(-1, keepdim=True)

    dispatch = sorted_dispatch(
        z, idx, w, num_experts
    )

    # One scalar synchronization per MoE layer.
    max_rows = int(
        dispatch.counts.max().item()
    )

    expert_output = grouped_expert_ffn(
        dispatch.packed_tokens,
        self.experts,
        dispatch.offsets,
        max_rows
    )

    weighted = (
        expert_output
        * dispatch.route_weights[:, None].to(z.dtype)
    ).to(z.dtype)

    out = torch.zeros_like(z).index_add(
        0,
        dispatch.token_ids,
        weighted
    )

    counts = (
        dispatch.counts.float()
        / (num_tokens * self.k)
    )

    aux = num_experts * (
        counts * p.mean(0)
    ).sum()

    z_loss = (
        router_logits.logsumexp(-1)
        .square()
        .mean()
    )

    if valid_indices is not None:

        out = torch.zeros_like(flat).index_copy(
            0,
            valid_indices,
            out
        )

    return (
        out.reshape_as(x),
        aux,
        z_loss,
        counts.detach()
    )


def enable_grouped_moe(model):

    count = 0

    for module in model.modules():

        if isinstance(module, MoE):

            module.forward = MethodType(
                grouped_moe_forward,
                module
            )

            count += 1

    return count
