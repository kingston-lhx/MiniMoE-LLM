"""Shared utilities for SFT and LoRA training."""

import json
import math
import hashlib
from pathlib import Path

import torch


def append_log(path, record):

    with open(path, "a", encoding="utf8") as f:
        f.write(json.dumps(record) + "\n")

    print(json.dumps(record), flush=True)


def fingerprint(paths):

    result = {}

    for path in paths:

        path = Path(path)

        h = hashlib.sha256()

        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1048576), b""):
                h.update(chunk)

        result[path.name] = h.hexdigest()

    return result


@torch.inference_mode()
def validate(model, loader, device, precision):

    was_training = model.training

    model.eval()

    ce_sum = 0.0
    supervised = 0
    valid = 0

    for batch in loader:

        x = batch["input_ids"].to(device)
        y = batch["labels"].to(device)
        mask = batch["attention_mask"].to(device)

        n = (y != -100).sum().item()

        with torch.autocast(
            "cuda",
            dtype=torch.bfloat16,
            enabled=precision == "bf16"
        ):

            r = model(
                x,
                y,
                attention_mask=mask
            )

        ce_sum += r["ce"].item() * n
        supervised += n
        valid += mask.sum().item()

    model.train(was_training)

    loss = ce_sum / supervised

    return {
        "val_loss": loss,
        "ppl": math.exp(loss),
        "supervised_tokens": supervised,
        "valid_tokens": valid
    }
