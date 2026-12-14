import torch
from dataclasses import dataclass


@dataclass
class DispatchResult:

    packed_tokens: torch.Tensor
    expert_ids: torch.Tensor
    token_ids: torch.Tensor
    route_weights: torch.Tensor
    counts: torch.Tensor
    offsets: torch.Tensor


def sorted_dispatch(x, idx, weights, num_experts):

    assert x.ndim == 2
    assert idx.ndim == 2
    assert idx.shape == weights.shape
    assert x.size(0) == idx.size(0)

    n, k = idx.shape

    flat_experts = idx.reshape(-1)

    flat_weights = weights.reshape(-1)

    token_ids = torch.arange(
        n, device=x.device
    ).repeat_interleave(k)

    sorted_experts, order = torch.sort(
        flat_experts,
        stable=True
    )

    sorted_tokens = token_ids.index_select(
        0, order
    )

    sorted_weights = flat_weights.index_select(
        0, order
    )

    packed_tokens = x.index_select(
        0, sorted_tokens
    )

    # Fixed-size expert counts.
    counts = torch.zeros(
        num_experts,
        device=x.device,
        dtype=torch.long
    )

    counts.scatter_add_(
        0,
        flat_experts,
        torch.ones_like(flat_experts)
    )

    offsets = torch.cat([
        counts.new_zeros(1),
        counts.cumsum(0)
    ])

    return DispatchResult(
        packed_tokens=packed_tokens,
        expert_ids=sorted_experts,
        token_ids=sorted_tokens,
        route_weights=sorted_weights,
        counts=counts,
        offsets=offsets
    )


def combine_tokens(
    expert_output,
    dispatch,
    num_tokens
):

    weighted = (
        expert_output
        * dispatch.route_weights[:, None].to(
            expert_output.dtype
        )
    )

    output = expert_output.new_zeros(
        num_tokens,
        expert_output.size(-1)
    )

    return output.index_add(
        0,
        dispatch.token_ids,
        weighted
    )
