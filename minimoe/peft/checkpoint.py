import os
import hashlib

from pathlib import Path

import torch

from minimoe.peft.lora import LoRALinear, inject_lora


def file_sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def adapter_state_dict(model):

    if any(
        isinstance(m, LoRALinear) and m.merged
        for m in model.modules()
    ):
        raise RuntimeError(
            "Unmerge adapters before saving"
        )

    return {
        name: p.detach().cpu().clone()
        for name, p in model.named_parameters()
        if p.requires_grad
    }


def save_adapter(
    model,
    path,
    base_model,
    target,
    rank,
    alpha,
    dropout=0.0,
    train_router=False
):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    weights = adapter_state_dict(model)

    if not weights:
        raise RuntimeError("No trainable parameters")

    state = {
        "format": "minimoe_lora_v1",

        "base_model_sha256":
            file_sha256(base_model),

        "config": {
            "target": target,
            "rank": rank,
            "alpha": alpha,
            "dropout": dropout,
            "train_router": train_router
        },

        "modules": [
            name
            for name, module in model.named_modules()
            if isinstance(module, LoRALinear)
        ],

        "adapter": weights,

        "trainable_parameters": sum(
            t.numel() for t in weights.values()
        )
    }

    tmp = path.with_suffix(
        path.suffix + ".tmp"
    )

    with open(tmp, "wb") as f:

        torch.save(state, f)

        f.flush()
        os.fsync(f.fileno())

    os.replace(tmp, path)

    return state["trainable_parameters"]


def load_adapter(
    model,
    path,
    base_model
):

    state = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    if state["format"] != "minimoe_lora_v1":
        raise ValueError("Invalid adapter format")

    if file_sha256(base_model) != state[
        "base_model_sha256"
    ]:
        raise ValueError(
            "Base model fingerprint mismatch"
        )

    names = inject_lora(
        model,
        **state["config"]
    )

    assert names == state["modules"]

    current = {
        name: p
        for name, p in model.named_parameters()
        if p.requires_grad
    }

    saved = state["adapter"]

    if set(current) != set(saved):
        raise ValueError(
            "Adapter parameter names mismatch"
        )

    for name, param in current.items():

        if param.shape != saved[name].shape:

            raise ValueError(
                f"Shape mismatch: {name}"
            )

        if not torch.isfinite(saved[name]).all():

            raise ValueError(
                f"Non-finite weights: {name}"
            )

    with torch.no_grad():

        for name, param in current.items():

            param.copy_(
                saved[name].to(
                    device=param.device,
                    dtype=param.dtype
                )
            )

    return state["config"]
