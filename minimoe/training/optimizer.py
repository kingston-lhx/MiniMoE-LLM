"""Shared optimization utilities for SFT and LoRA training."""

import math

import torch


def build_optimizer(parameters, *, lr, weight_decay):

    return torch.optim.AdamW(
        parameters,
        lr=lr,
        weight_decay=weight_decay
    )


def build_scheduler(
    optimizer,
    *,
    total_steps,
    warmup_ratio
):

    warmup = max(
        1,
        int(total_steps * warmup_ratio)
    )

    def lr_lambda(step):

        if step < warmup:
            return (step + 1) / warmup

        progress = min(
            1.0,
            (step - warmup) /
            max(1, total_steps - warmup)
        )

        return 0.1 + 0.9 * (
            1 + math.cos(math.pi * progress)
        ) / 2

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda
    )


def build_scaler():

    return torch.amp.GradScaler(
        "cuda",
        enabled=False
    )


def optimization_step(
    parameters,
    optimizer,
    scheduler
):

    grad_norm = torch.nn.utils.clip_grad_norm_(
        parameters,
        1.0,
        error_if_nonfinite=True
    )

    optimizer.step()
    scheduler.step()

    optimizer.zero_grad(set_to_none=True)

    return grad_norm
