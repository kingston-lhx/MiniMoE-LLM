import os

from pathlib import Path

import torch

from minimoe.utils.checkpoint import (
    atomic_save,
    get_rng_state
)

from minimoe.peft.checkpoint import adapter_state_dict


def save_checkpoint(
    out, model, optimizer, scheduler, scaler,
    config, args, step, epoch, batch_cursor,
    epoch_generator_state, best_loss,
    cumulative_tokens, keep
):

    out = Path(out)

    state = {
        "format": "minimoe_lora_resume_v1",

        "config": config,
        "args": vars(args).copy(),

        "adapter": adapter_state_dict(model),

        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),

        "step": step,
        "epoch": epoch,
        "batch_cursor": batch_cursor,

        "epoch_generator_state":
            epoch_generator_state,

        "best_loss": best_loss,
        "cumulative_tokens": cumulative_tokens,

        "rng": get_rng_state()
    }

    path = out / f"resume_{step:08d}.pt"

    atomic_save(state, path)

    tmp_link = out / "latest.tmp"

    tmp_link.unlink(missing_ok=True)
    tmp_link.symlink_to(path.name)

    os.replace(
        tmp_link,
        out/"latest.pt"
    )

    files = sorted(out.glob("resume_*.pt"))

    for old in files[:-max(1, keep)]:
        old.unlink()

    print(
        f"LoRA training checkpoint saved: {path}",
        flush=True
    )


def load_checkpoint(
    path, model, optimizer, scheduler, scaler
):

    # 仅加载自己生成的可信训练检查点

    state = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    if state["format"] != "minimoe_lora_resume_v1":
        raise ValueError("Invalid checkpoint format")

    current = {
        name: param
        for name, param in model.named_parameters()
        if param.requires_grad
    }

    saved = state["adapter"]

    if set(current) != set(saved):
        raise ValueError("Adapter names mismatch")

    for name, param in current.items():

        if param.shape != saved[name].shape:
            raise ValueError(
                f"Shape mismatch: {name}"
            )

        if not torch.isfinite(saved[name]).all():
            raise ValueError(
                f"Non-finite parameter: {name}"
            )

    with torch.no_grad():

        for name, param in current.items():

            param.copy_(
                saved[name].to(
                    device=param.device,
                    dtype=param.dtype
                )
            )

    optimizer.load_state_dict(
        state["optimizer"]
    )

    scheduler.load_state_dict(
        state["scheduler"]
    )

    scaler.load_state_dict(
        state["scaler"]
    )

    return state
