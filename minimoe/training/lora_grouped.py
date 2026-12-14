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

from minimoe.utils.checkpoint import restore_rng_state

from minimoe.peft.verify_frozen import (
    frozen_parameter_hashes,
    verify_frozen_parameters
)

from minimoe.peft.resume import (
    save_checkpoint,
    load_checkpoint
)

from minimoe.peft.lora import (
    inject_lora,
    parameter_statistics
)

from minimoe.peft.checkpoint import (
    save_adapter,
    file_sha256
)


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


def main():

    p = argparse.ArgumentParser()

    p.add_argument("--init", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out", required=True)

    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument(
        "--precision",
        choices=["fp32", "bf16"],
        default="bf16"
    )

    p.add_argument("--eval_interval", type=int, default=20)
    p.add_argument("--resume_interval", type=int, default=20)
    p.add_argument("--keep_checkpoints", type=int, default=1)
    p.add_argument("--stop_after", type=int, default=0)
    p.add_argument("--resume")
    p.add_argument("--deterministic", action="store_true")

    p.add_argument(
        "--target",
        choices=[
            "attention",
            "expert",
            "attention_expert"
        ],
        default="attention_expert"
    )

    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16)
    p.add_argument("--dropout", type=float, default=0.0)

    p.add_argument(
        "--train_router",
        action="store_true"
    )

    p.add_argument(
        "--moe_backend", choices=["loop", "batched", "grouped"],
        default="loop"
    )
    p.add_argument("--router_fp32", action="store_true")

    a = p.parse_args()

    if a.moe_backend != "loop" and a.dropout != 0.0:
        p.error("Optimized MoE backends require --dropout 0")
    if a.moe_backend != "loop" and a.deterministic:
        p.error("Deterministic execution is not validated for optimized MoE backends")
    if a.moe_backend == "grouped" and a.precision != "bf16":
        p.error("Formal grouped training is currently restricted to BF16")
    if a.moe_backend == "grouped" and not a.router_fp32:
        p.error("Grouped training requires --router_fp32 for the validated configuration")

    assert a.epochs > 0
    assert a.batch > 0
    assert a.accum > 0
    assert a.eval_interval > 0
    assert a.resume_interval > 0
    assert a.keep_checkpoints >= 1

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

    a.base_model_sha256 = file_sha256(a.init)

    lora_config = {
        "target": a.target,
        "rank": a.rank,
        "alpha": a.alpha,
        "dropout": a.dropout,
        "train_router": a.train_router
    }

    names = inject_lora(
        model,
        **lora_config
    )

    # Enable compute backends after LoRA injection, without replacing parameters.
    if a.moe_backend == "batched":
        from minimoe.backends.batched import enable_batched_moe
        assert c.moe and enable_batched_moe(model) == c.layers
    elif a.moe_backend == "grouped":
        from minimoe.backends.grouped import enable_grouped_moe
        assert c.moe and enable_grouped_moe(model) == c.layers

    if a.router_fp32:
        from minimoe.backends.router_fp32 import enable_fp32_router
        assert c.moe and enable_fp32_router(model) == c.layers

    print(json.dumps({
        "moe_backend": a.moe_backend,
        "router_fp32": a.router_fp32,
        "precision": a.precision
    }), flush=True)

    trainable_params = [
        param
        for param in model.parameters()
        if param.requires_grad
    ]

    assert trainable_params

    frozen_before = frozen_parameter_hashes(model)

    print(
        "Frozen tensors:", len(frozen_before),
        flush=True
    )

    print(json.dumps({
        "lora_config": lora_config,
        "injected_modules": len(names),
        **parameter_statistics(model)
    }), flush=True)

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

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=a.lr,
        weight_decay=a.weight_decay
    )

    warmup = max(
        1,
        int(total_steps * a.warmup_ratio)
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

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=False
    )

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
            "eval_interval", "data_fingerprint",
            "target", "rank", "alpha",
            "dropout", "train_router",
            "base_model_sha256"
        ]:

            if state["args"][key] != getattr(a, key):
                raise ValueError(
                    f"Resume mismatch: {key}"
                )

        # Legacy checkpoints predate these flags and used the loop backend.
        for key, default in [("moe_backend", "loop"), ("router_fp32", False)]:
            if state["args"].get(key, default) != getattr(a, key):
                raise ValueError(f"Resume mismatch: {key}")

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
        for f in ["train.jsonl", "latest.pt", "best_adapter.pt"]
    ):

        raise RuntimeError(
            "Output already contains a training run"
        )

    (out/"execution_config.json").write_text(json.dumps(vars(a), indent=2))

    writer = SummaryWriter(
        str(out/"tensorboard"),
        purge_step=step+1 if a.resume else None
    )

    def save_weights(filename):

        count = save_adapter(
            model,
            out/filename,
            a.init,
            **lora_config
        )

        print(
            f"Adapter saved: {filename}, "
            f"parameters={count:,}",
            flush=True
        )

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

        save_weights("best_adapter.pt")

    print(json.dumps({
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "parameters": sum(
            p.numel() for p in model.parameters()
        )
    }), flush=True)

    model.train()

    optimizer.zero_grad(set_to_none=True)

    end_step = (
        min(total_steps, a.stop_after)
        if a.stop_after
        else total_steps
    )

    torch.cuda.reset_peak_memory_stats()

    for epoch in range(start_epoch, a.epochs):

        if step >= end_step:
            break

        sampler.set_epoch(epoch)

        it = iter(train_loader)

        batch_cursor = cursor if epoch == start_epoch else 0

        for _ in range(batch_cursor):
            next(it)

        while step < end_step:

            start = time.perf_counter()

            micro_batches = list(
                islice(it, a.accum)
            )

            if not micro_batches:
                break

            supervised = sum(
                (b["labels"] != -100).sum().item()
                for b in micro_batches
            )

            valid = sum(
                b["attention_mask"].sum().item()
                for b in micro_batches
            )

            allocated = sum(
                b["input_ids"].numel()
                for b in micro_batches
            )

            assert supervised > 0
            assert valid > 0

            ce_log = 0.0
            aux_log = 0.0
            z_log = 0.0

            route = None

            lr_used = optimizer.param_groups[0]["lr"]

            for batch in micro_batches:

                n = (
                    batch["labels"] != -100
                ).sum().item()

                v = batch["attention_mask"].sum().item()

                x = batch["input_ids"].to(device)
                y = batch["labels"].to(device)
                mask = batch["attention_mask"].to(device)

                with torch.autocast(
                    "cuda",
                    dtype=torch.bfloat16,
                    enabled=a.precision == "bf16"
                ):

                    r = model(
                        x,
                        y,
                        attention_mask=mask
                    )

                    ce = r["ce"] * (n/supervised)

                    aux = r["aux"] * (v/valid)

                    z = r["z_loss"] * (v/valid)

                    loss = (
                        ce
                        + c.aux_weight * aux
                        + c.z_weight * z
                    )

                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite loss")

                loss.backward()

                ce_log += ce.detach().item()
                aux_log += aux.detach().item()
                z_log += z.detach().item()

                if r["counts"]:

                    counts = torch.stack(
                        r["counts"]
                    ).detach() * (v/valid)

                    route = (
                        counts
                        if route is None
                        else route + counts
                    )

                batch_cursor += 1

                del r, loss, ce, aux, z

            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable_params,
                1.0,
                error_if_nonfinite=True
            )

            optimizer.step()
            scheduler.step()

            optimizer.zero_grad(set_to_none=True)

            torch.cuda.synchronize()

            elapsed = time.perf_counter() - start

            step += 1
            cumulative_tokens += supervised

            record = {
                "step": step,
                "moe_backend": a.moe_backend,
                "router_fp32": a.router_fp32,
                "epoch": epoch,
                "batch_cursor": batch_cursor,
                "ce": ce_log,
                "aux": aux_log,
                "z_loss": z_log,
                "loss": (
                    ce_log
                    + c.aux_weight * aux_log
                    + c.z_weight * z_log
                ),
                "lr": lr_used,
                "grad_norm": grad_norm.item(),
                "allocated_tokens": allocated,
                "valid_tokens": valid,
                "supervised_tokens": supervised,
                "cumulative_tokens": cumulative_tokens,
                "padding_ratio": 1-valid/allocated,
                "tokens_per_sec": valid/elapsed,
                "supervised_tokens_per_sec": supervised/elapsed,
                "peak_mib": (
                    torch.cuda.max_memory_allocated()/2**20
                ),
                "expert_fraction": (
                    route.cpu().tolist()
                    if route is not None else None
                )
            }

            append_log(
                out/"train.jsonl",
                record
            )

            for key in [
                "ce", "aux", "z_loss",
                "lr", "grad_norm",
                "padding_ratio",
                "tokens_per_sec",
                "supervised_tokens_per_sec",
                "peak_mib"
            ]:

                writer.add_scalar(
                    f"train/{key}",
                    record[key],
                    step
                )

            if (
                step % a.eval_interval == 0
                or step == total_steps
            ):

                result = validate(
                    model,
                    val_loader,
                    device,
                    a.precision
                )

                result["step"] = step

                append_log(
                    out/"val.jsonl",
                    result
                )

                writer.add_scalar(
                    "val/loss",
                    result["val_loss"],
                    step
                )

                writer.add_scalar(
                    "val/ppl",
                    result["ppl"],
                    step
                )

                if result["val_loss"] < best_loss:

                    best_loss = result["val_loss"]

                    save_weights("best_adapter.pt")

            if (
                step % a.resume_interval == 0
                or step == end_step
            ):

                save_checkpoint(
                    out=out,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    config=asdict(c),
                    args=a,
                    step=step,
                    epoch=epoch,
                    batch_cursor=batch_cursor,
                    epoch_generator_state=generator.get_state(),
                    best_loss=best_loss,
                    cumulative_tokens=cumulative_tokens,
                    keep=a.keep_checkpoints
                )

            if step >= end_step:
                break

        cursor = 0

    frozen_after = frozen_parameter_hashes(model)

    verify_frozen_parameters(
        frozen_before,
        frozen_after
    )

    (out/"frozen_check.json").write_text(
        json.dumps({
            "status": "PASS",
            "frozen_tensors": len(frozen_before),
            "changed_tensors": 0
        }, indent=2)
    )

    save_weights("final_adapter.pt")

    writer.close()

    print(json.dumps({
        "completed_steps": step,
        "total_steps": total_steps,
        "best_val_loss": best_loss,
        "cumulative_supervised_tokens": cumulative_tokens
    }), flush=True)


if __name__ == "__main__":
    main()
