import os
import math
import time
import json
import random
import argparse
import hashlib

from pathlib import Path
from dataclasses import asdict
from itertools import islice

import numpy as np
import torch

from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from minimoe.models.transformer import LM, Config

from minimoe.data_pipeline.sft import (
    SFTDataset,
    PretokenizedSFTDataset,
    SFTCollator,
    LengthBucketSampler
)

from minimoe.utils.checkpoint import (
    atomic_save,
    save_checkpoint,
    load_checkpoint,
    restore_rng_state
)

from minimoe.training.config import (
    add_common_arguments,
    validate_common_config,
)

from minimoe.training.optimizer import (
    build_optimizer,
    build_scheduler,
    build_scaler,
    optimization_step,
)

from minimoe.training.trainer import run_training_loop

from minimoe.training.common import (
    append_log,
    fingerprint,
    validate,
)








def main():

    p = argparse.ArgumentParser()

    add_common_arguments(p, default_lr=2e-5)

    a = p.parse_args()

    validate_common_config(a)

    if a.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = False

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)

    device = torch.device("cuda")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    data = Path(a.data)

    ck = torch.load(
        a.init,
        map_location="cpu",
        weights_only=True
    )

    c = Config(**ck["config"])

    model = LM(c).to(device)
    model.load_state_dict(ck["model"])

    del ck

    meta = json.loads((data/"meta.json").read_text())

    use_mmap = (
        meta.get("storage") == "flattened_sft_v1"
    )

    if use_mmap:

        train_ds = PretokenizedSFTDataset(
            data, "train"
        )

        val_ds = PretokenizedSFTDataset(
            data, "val"
        )

        assert meta["context"] <= c.context
        assert meta["vocab_size"] == c.vocab_size

        assert hashlib.sha256(
            Path(a.tokenizer).read_bytes()
        ).hexdigest() == meta["tokenizer_sha256"]

        print("Data backend: Memory Mapping")

    else:

        train_ds = SFTDataset(
            data/"train.jsonl",
            a.tokenizer,
            context=c.context
        )

        val_ds = SFTDataset(
            data/"val.jsonl",
            a.tokenizer,
            context=c.context
        )

        print("Data backend: Raw JSONL")

    collator = SFTCollator(
        train_ds.pad,
        context=c.context
    )

    sampler = LengthBucketSampler(
        train_ds.lengths,
        batch_size=a.batch,
        bucket_size=256,
        seed=a.seed
    )

    generator = torch.Generator().manual_seed(a.seed)

    train_loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        collate_fn=collator,
        generator=generator
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=a.batch,
        shuffle=False,
        collate_fn=collator,
        generator=torch.Generator().manual_seed(a.seed)
    )

    steps_per_epoch = math.ceil(
        len(train_loader) / a.accum
    )

    total_steps = a.epochs * steps_per_epoch

    a.total_steps = total_steps

    if use_mmap:

        files = [data/"meta.json", Path(a.tokenizer)]

        for split in ["train", "val"]:
            for suffix in ["ids", "mask", "offsets"]:
                files.append(
                    data/f"{split}_{suffix}.npy"
                )

        a.data_fingerprint = fingerprint(files)

        for name, digest in meta["file_hashes"].items():
            if name in a.data_fingerprint:
                assert a.data_fingerprint[name] == digest, name

    else:

        a.data_fingerprint = fingerprint([
            data/"train.jsonl",
            data/"val.jsonl",
            a.tokenizer
        ])

    optimizer = build_optimizer(
        model.parameters(),
        lr=a.lr,
        weight_decay=a.weight_decay
    )

    scheduler = build_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup_ratio=a.warmup_ratio
    )

    scaler = build_scaler()

    step = 0
    start_epoch = 0
    cursor = 0
    best_loss = float("inf")
    cumulative_tokens = 0

    if a.resume:

        state = load_checkpoint(
            a.resume,
            model,
            optimizer,
            scheduler,
            scaler
        )

        assert state["config"] == asdict(c)

        for key in [
            "epochs", "batch", "accum",
            "lr", "weight_decay", "seed",
            "precision", "total_steps",
            "warmup_ratio", "deterministic",
            "eval_interval", "data_fingerprint"
        ]:

            if state["args"][key] != getattr(a, key):
                raise ValueError(
                    f"Resume mismatch: {key}"
                )

        step = state["step"]
        start_epoch = state["epoch"]
        cursor = state["batch_cursor"]

        best_loss = state["best_loss"]
        cumulative_tokens = state["cumulative_tokens"]

        generator.set_state(
            state["epoch_generator_state"]
        )

        restore_rng_state(state["rng"])

        del state

        for filename in ["train.jsonl", "val.jsonl"]:

            path = out / filename

            if path.exists():

                records = [
                    json.loads(line)
                    for line in path.read_text().splitlines()
                    if line.strip()
                ]

                path.write_text("".join(
                    json.dumps(r) + "\n"
                    for r in records
                    if r["step"] <= step
                ))

        print(
            f"Resumed: step={step}, "
            f"epoch={start_epoch}, cursor={cursor}"
        )

    elif any(
        (out/f).exists()
        for f in ["train.jsonl", "latest.pt", "best.pt"]
    ):

        raise RuntimeError(
            "Output already contains a training run"
        )

    writer = SummaryWriter(
        str(out/"tensorboard"),
        purge_step=step+1 if a.resume else None
    )

    def save_weights(filename):

        atomic_save({
            "config": asdict(c),
            "model": model.state_dict()
        }, out/filename)

    if not a.resume:

        baseline = validate(
            model, val_loader, device, a.precision
        )

        baseline["step"] = 0

        append_log(
            out/"val.jsonl",
            baseline
        )

        best_loss = baseline["val_loss"]

        save_weights("best.pt")

    print(json.dumps({
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "parameters": sum(
            p.numel() for p in model.parameters()
        )
    }), flush=True)

    step, best_loss, cumulative_tokens = run_training_loop(
        model=model,
        c=c,
        a=a,
        device=device,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        train_loader=train_loader,
        val_loader=val_loader,
        sampler=sampler,
        generator=generator,
        writer=writer,
        out=out,
        total_steps=total_steps,
        step=step,
        start_epoch=start_epoch,
        cursor=cursor,
        best_loss=best_loss,
        cumulative_tokens=cumulative_tokens,
        get_parameters=model.parameters,
        save_weights=save_weights,
        save_checkpoint=save_checkpoint,
        best_filename="best.pt",
        extra_log_fields={},
    )

    save_weights("model.pt")

    writer.close()

    print(json.dumps({
        "completed_steps": step,
        "total_steps": total_steps,
        "best_val_loss": best_loss,
        "cumulative_supervised_tokens": cumulative_tokens
    }), flush=True)


if __name__ == "__main__":
    main()
