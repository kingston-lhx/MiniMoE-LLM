import copy
import json

import torch

from model import Config, LM
from lora import inject_lora, LoRALinear
from moe_grouped import enable_grouped_moe


def relative_error(a, b):

    a = a.detach().float()
    b = b.detach().float()

    return (
        torch.linalg.vector_norm(a-b)
        / torch.linalg.vector_norm(a).clamp_min(1e-12)
    ).item()


def test(mode, precision):

    torch.manual_seed(42)

    c = Config(
        vocab_size=1024,
        dim=128,
        hidden=256,
        heads=4,
        kv_heads=2,
        layers=2,
        context=128,
        experts=8,
        top_k=2,
        moe=True
    )

    ref = LM(c).cuda()

    if mode != "full":

        inject_lora(
            ref,
            target=mode,
            rank=8,
            alpha=16
        )

        with torch.no_grad():

            for m in ref.modules():

                if isinstance(m, LoRALinear):

                    m.lora_B.normal_(0, 0.01)

    opt = copy.deepcopy(ref)

    assert enable_grouped_moe(opt) == c.layers

    assert list(ref.state_dict()) == list(
        opt.state_dict()
    )

    ref_params = {
        n: p for n, p in ref.named_parameters()
        if p.requires_grad
    }

    opt_params = {
        n: p for n, p in opt.named_parameters()
        if p.requires_grad
    }

    assert ref_params.keys() == opt_params.keys()

    initial = {
        n: p.detach().clone()
        for n, p in ref_params.items()
    }

    ref_optimizer = torch.optim.AdamW(
        ref_params.values(),
        lr=2e-4,
        weight_decay=0.01
    )

    opt_optimizer = torch.optim.AdamW(
        opt_params.values(),
        lr=2e-4,
        weight_decay=0.01
    )

    x = torch.randint(
        0, c.vocab_size,
        (4, 128),
        device="cuda"
    )

    y = torch.randint_like(x, c.vocab_size)

    mask = torch.ones_like(
        x, dtype=torch.bool
    )

    mask[0, 96:] = False
    mask[1, 72:] = False

    y[~mask] = -100

    def forward(model):

        with torch.autocast(
            "cuda",
            dtype=torch.bfloat16,
            enabled=precision == "bf16"
        ):

            return model(
                x, y,
                attention_mask=mask
            )

    a = forward(ref)
    b = forward(opt)

    assert torch.isfinite(a["loss"])
    assert torch.isfinite(b["loss"])

    logits_error = relative_error(
        a["logits"], b["logits"]
    )

    loss_error = abs(
        a["loss"].item()-b["loss"].item()
    )

    route_error = max(
        (x-y).abs().max().item()
        for x, y in zip(a["counts"], b["counts"])
    )

    a["loss"].backward()
    b["loss"].backward()

    grad_diff_sq = 0.0
    grad_ref_sq = 0.0

    for name, pa in ref_params.items():

        pb = opt_params[name]

        assert pa.grad is not None
        assert pb.grad is not None

        assert torch.isfinite(pa.grad).all()
        assert torch.isfinite(pb.grad).all()

        ga = pa.grad.float()
        gb = pb.grad.float()

        grad_diff_sq += (
            (ga-gb).square().sum().item()
        )

        grad_ref_sq += (
            ga.square().sum().item()
        )

    grad_error = (
        grad_diff_sq
        / max(grad_ref_sq, 1e-24)
    )**0.5

    torch.nn.utils.clip_grad_norm_(
        ref_params.values(), 1.0
    )

    torch.nn.utils.clip_grad_norm_(
        opt_params.values(), 1.0
    )


    gradient_details = {}

    for name, pa in ref_params.items():

        pb = opt_params[name]

        ga = pa.grad.detach().float()
        gb = pb.grad.detach().float()

        gradient_details[name] = {
            "name": name,
            "numel": ga.numel(),
            "gradient_relative_l2": relative_error(ga, gb),
            "reference_gradient_norm": ga.norm().item(),
            "gradient_max_error": (ga-gb).abs().max().item(),
            "sign_flip_count": (
                (ga * gb) < 0
            ).sum().item(),
            "sign_flip_ratio": (
                (ga * gb) < 0
            ).float().mean().item(),
            "reference_zero_ratio": (
                ga == 0
            ).float().mean().item(),
            "grouped_zero_ratio": (
                gb == 0
            ).float().mean().item()
        }

    ref_optimizer.step()
    opt_optimizer.step()

    update_diff_sq = 0.0
    update_ref_sq = 0.0

    for name, pa in ref_params.items():

        pb = opt_params[name]

        da = pa.detach()-initial[name]
        db = pb.detach()-initial[name]

        update_diff_sq += (
            (da-db).square().sum().item()
        )

        update_ref_sq += (
            da.square().sum().item()
        )

    update_error = (
        update_diff_sq
        / max(update_ref_sq, 1e-24)
    )**0.5


    for name, pa in ref_params.items():

        pb = opt_params[name]

        da = pa.detach()-initial[name]
        db = pb.detach()-initial[name]

        gradient_details[name].update({
            "update_relative_l2": relative_error(da, db),
            "update_max_error": (da-db).abs().max().item(),
            "update_diff_sq": (da-db).square().sum().item(),
            "update_ref_sq": da.square().sum().item(),
            "parameter_relative_l2": relative_error(pa, pb)
        })

    details = sorted(
        gradient_details.values(),
        key=lambda r: r["update_diff_sq"],
        reverse=True
    )

    from pathlib import Path

    out = Path("results/profiling")
    out.mkdir(parents=True, exist_ok=True)

    (out/"bf16_gradient_diagnostic.json").write_text(
        json.dumps(details, indent=2)
    )

    print("\\n===== Top 20 Parameter Errors =====")

    for row in details[:20]:
        print(json.dumps(row), flush=True)

    result = {
        "mode": mode,
        "precision": precision,
        "reference_loss": a["loss"].item(),
        "grouped_loss": b["loss"].item(),
        "loss_absolute_error": loss_error,
        "logits_relative_l2": logits_error,
        "gradient_relative_l2": grad_error,
        "update_relative_l2": update_error,
        "route_max_error": route_error
    }

    print(json.dumps(result), flush=True)

    if precision == "fp32":

        assert logits_error < 1e-4
        assert loss_error < 1e-5
        assert grad_error < 1e-4
        assert update_error < 1e-2

    else:

        assert logits_error < 0.03
        assert loss_error < 0.03
        assert grad_error < 0.05
        assert update_error < 0.15

    print("PASS:", mode, precision)



test("attention_expert", "bf16")
