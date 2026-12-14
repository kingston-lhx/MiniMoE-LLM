import os
import random
from pathlib import Path

import numpy as np
import torch


def get_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        )
    }


def restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])

    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def atomic_save(state, path):
    path = Path(path)
    tmp = path.with_suffix(".tmp")

    with open(tmp, "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())

    os.replace(tmp, path)


def save_checkpoint(
    out, model, optimizer, scheduler, scaler,
    config, args, step, epoch, batch_cursor,
    epoch_generator_state, best_loss,
    cumulative_tokens, keep
):
    out = Path(out)

    state = {
        "config": config,
        "args": vars(args).copy(),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "step": step,
        "epoch": epoch,
        "batch_cursor": batch_cursor,
        "epoch_generator_state": epoch_generator_state,
        "best_loss": best_loss,
        "cumulative_tokens": cumulative_tokens,
        "rng": get_rng_state()
    }

    path = out / f"resume_{step:08d}.pt"

    atomic_save(state, path)

    # latest.pt 使用符号链接，避免重复存储
    tmp_link = out / "latest.tmp"
    tmp_link.unlink(missing_ok=True)
    tmp_link.symlink_to(path.name)

    os.replace(tmp_link, out / "latest.pt")

    files = sorted(out.glob("resume_*.pt"))

    for old in files[:-max(1, keep)]:
        old.unlink()

    print(f"Full checkpoint saved: {path}", flush=True)


def load_checkpoint(path, model, optimizer, scheduler, scaler):
    # 仅加载自己生成且可信的完整 checkpoint
    state = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])

    return state
