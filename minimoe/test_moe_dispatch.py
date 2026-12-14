import torch

from moe_dispatch import (
    sorted_dispatch,
    combine_tokens
)


def test(n, d, e, k):

    torch.manual_seed(42)

    x = torch.randn(
        n, d,
        device="cuda",
        requires_grad=True
    )

    logits = torch.randn(
        n, e,
        device="cuda",
        requires_grad=True
    )

    p = logits.softmax(-1)
    w, idx = p.topk(k, dim=-1)

    if k > 1:
        w = w / w.sum(-1, keepdim=True)

    dispatch = sorted_dispatch(
        x, idx, w, e
    )

    assert dispatch.packed_tokens.shape == (n*k, d)

    assert dispatch.counts.sum().item() == n*k

    assert dispatch.offsets[-1].item() == n*k

    assert torch.all(
        dispatch.expert_ids[1:]
        >= dispatch.expert_ids[:-1]
    )

    expert_weight = torch.randn(
        e, d, d,
        device="cuda"
    ) / d**0.5

    ref = torch.zeros_like(x)

    for i in range(e):

        r, j = torch.where(idx == i)

        values = (
            x[r] @ expert_weight[i]
        ) * w[r, j, None]

        ref = ref.index_add(0, r, values)

    outputs = []

    offsets = dispatch.offsets.cpu().tolist()

    for i in range(e):

        start = offsets[i]
        end = offsets[i+1]

        values = (
            dispatch.packed_tokens[start:end]
            @ expert_weight[i]
        )

        outputs.append(values)

    packed_output = torch.cat(outputs, dim=0)

    actual = combine_tokens(
        packed_output,
        dispatch,
        n
    )

    error = (ref-actual).abs().max().item()

    assert torch.allclose(
        ref,
        actual,
        atol=1e-5,
        rtol=1e-4
    )

    grad = torch.randn_like(ref)

    ref_grad = torch.autograd.grad(
        ref,
        (x, logits),
        grad_outputs=grad,
        retain_graph=True
    )

    actual_grad = torch.autograd.grad(
        actual,
        (x, logits),
        grad_outputs=grad
    )

    for a, b in zip(ref_grad, actual_grad):

        assert torch.allclose(
            a, b,
            atol=1e-5,
            rtol=1e-4
        )

    print({
        "tokens": n,
        "dimension": d,
        "experts": e,
        "top_k": k,
        "forward_max_error": error,
        "input_gradient_max_error":
            (ref_grad[0]-actual_grad[0]).abs().max().item(),
        "router_gradient_max_error":
            (ref_grad[1]-actual_grad[1]).abs().max().item(),
        "status": "PASS"
    })


for n, k in [
    (1, 2),
    (128, 1),
    (512, 2),
    (2048, 2),
    (4096, 2),
    (8192, 2)
]:

    test(n, 512, 8, k)

print("Sorted Token Dispatch: PASS")
