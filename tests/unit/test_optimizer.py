import copy
import math

import pytest
import torch

from minimoe.training.optimizer import (
    build_optimizer,
    build_scheduler,
    build_scaler,
    optimization_step,
)

pytestmark = pytest.mark.cpu


def test_scheduler_exact_equivalence():

    total_steps = 2308
    warmup = 115
    lr = 2e-4

    p = torch.nn.Parameter(torch.ones(1))

    optimizer = build_optimizer(
        [p],
        lr=lr,
        weight_decay=0.01,
    )

    scheduler = build_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup_ratio=0.05,
    )

    for step in range(total_steps + 1):

        if step < warmup:
            ratio = (step + 1) / warmup
        else:
            progress = min(
                1.0,
                (step - warmup) /
                max(1, total_steps - warmup),
            )

            ratio = 0.1 + 0.9 * (
                1 + math.cos(math.pi * progress)
            ) / 2

        assert optimizer.param_groups[0]["lr"] == lr * ratio

        optimizer.step()
        scheduler.step()


def test_optimizer_exact_equivalence():

    torch.manual_seed(42)

    model_a = torch.nn.Linear(16, 8)
    model_b = copy.deepcopy(model_a)

    opt_a = torch.optim.AdamW(
        model_a.parameters(),
        lr=2e-4,
        weight_decay=0.01,
    )

    opt_b = build_optimizer(
        model_b.parameters(),
        lr=2e-4,
        weight_decay=0.01,
    )

    sch_a = build_scheduler(
        opt_a,
        total_steps=20,
        warmup_ratio=0.1,
    )

    sch_b = build_scheduler(
        opt_b,
        total_steps=20,
        warmup_ratio=0.1,
    )

    for step in range(20):

        x = torch.randn(4, 16)
        y = torch.randn(4, 8)

        (model_a(x) - y).square().mean().backward()
        (model_b(x) - y).square().mean().backward()

        norm_a = torch.nn.utils.clip_grad_norm_(
            model_a.parameters(),
            1.0,
            error_if_nonfinite=True,
        )

        opt_a.step()
        sch_a.step()
        opt_a.zero_grad(set_to_none=True)

        norm_b = optimization_step(
            model_b.parameters(),
            opt_b,
            sch_b,
        )

        assert torch.equal(norm_a, norm_b)

        assert opt_a.param_groups[0]["lr"] == \
               opt_b.param_groups[0]["lr"]

        for a, b in zip(
            model_a.parameters(),
            model_b.parameters(),
        ):
            assert torch.equal(a, b)
            assert a.grad is None
            assert b.grad is None

        for pa, pb in zip(
            model_a.parameters(),
            model_b.parameters(),
        ):
            for key in opt_a.state[pa]:
                va = opt_a.state[pa][key]
                vb = opt_b.state[pb][key]

                if isinstance(va, torch.Tensor):
                    assert torch.equal(va, vb)
                else:
                    assert va == vb


def test_scaler_disabled():
    assert not build_scaler().is_enabled()


def test_nonfinite_gradient_rejected():

    p = torch.nn.Parameter(torch.ones(1))

    optimizer = build_optimizer(
        [p],
        lr=2e-4,
        weight_decay=0.01,
    )

    scheduler = build_scheduler(
        optimizer,
        total_steps=20,
        warmup_ratio=0.1,
    )

    p.grad = torch.full_like(p, float("nan"))

    with pytest.raises(RuntimeError):
        optimization_step(
            [p],
            optimizer,
            scheduler,
        )
