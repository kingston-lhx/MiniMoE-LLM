import torch
import torch.nn.functional as F

from minimoe.peft.lora import LoRALinear


def batched_linear(x, modules):

    first = modules[0]

    if isinstance(first, LoRALinear):

        assert all(
            isinstance(m, LoRALinear)
            for m in modules
        )

        assert all(
            not m.merged
            for m in modules
        )

        assert all(
            m.dropout.p == 0.0
            for m in modules
        )

        assert all(
            m.scaling == first.scaling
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

        result = torch.bmm(
            x, weight.transpose(1, 2)
        )

        delta = torch.bmm(
            x, a.transpose(1, 2)
        )

        delta = torch.bmm(
            delta, b.transpose(1, 2)
        )

        return result + delta * first.scaling

    weight = torch.stack([
        m.weight for m in modules
    ])

    return torch.bmm(
        x, weight.transpose(1, 2)
    )


def batched_expert_ffn(x, experts):

    gate = batched_linear(
        x, [e.g for e in experts]
    )

    up = batched_linear(
        x, [e.u for e in experts]
    )

    hidden = F.silu(gate) * up

    return batched_linear(
        hidden, [e.o for e in experts]
    )


def batched_moe_forward(
    self,
    x,
    attention_mask=None
):

    flat = x.reshape(-1, x.size(-1))
    valid_indices = None

    if attention_mask is not None:

        assert attention_mask.shape == x.shape[:2]

        valid_indices = torch.where(
            attention_mask.reshape(-1).bool()
        )[0]

        z = flat.index_select(0, valid_indices)

    else:
        z = flat

    num_tokens, dim = z.shape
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

    routes = [
        torch.where(idx == i)
        for i in range(num_experts)
    ]

    lengths = [
        r.numel() for r, j in routes
    ]

    max_tokens = max(lengths)

    packed = torch.stack([
        F.pad(
            z.index_select(0, r),
            (0, 0, 0, max_tokens-r.numel())
        )
        for r, j in routes
    ])

    expert_output = batched_expert_ffn(
        packed,
        self.experts
    )

    rows = []
    values = []

    for i, (r, j) in enumerate(routes):

        val = (
            expert_output[i, :lengths[i]]
            * w[r, j, None].to(z.dtype)
        )

        rows.append(r)
        values.append(val.to(z.dtype))

    rows = torch.cat(rows, dim=0)
    values = torch.cat(values, dim=0)

    out = torch.zeros_like(z).index_add(
        0, rows, values
    )

    counts = F.one_hot(
        idx, num_experts
    ).float().mean((0, 1))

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
            0, valid_indices, out
        )

    return (
        out.reshape_as(x),
        aux,
        z_loss,
        counts.detach()
    )


def enable_batched_moe(model):

    from types import MethodType
    from minimoe.models.transformer import MoE

    count = 0

    for module in model.modules():

        if isinstance(module, MoE):

            module.forward = MethodType(
                batched_moe_forward,
                module
            )

            count += 1

    return count
