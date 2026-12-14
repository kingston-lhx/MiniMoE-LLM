"""Shared token-weighted training engine for SFT and LoRA."""

import time
from itertools import islice
from dataclasses import asdict

import torch

from minimoe.training.common import append_log, validate
from minimoe.training.optimizer import optimization_step


def run_training_loop(
    *,
    model,
    c,
    a,
    device,
    optimizer,
    scheduler,
    scaler,
    train_loader,
    val_loader,
    sampler,
    generator,
    writer,
    out,
    total_steps,
    step,
    start_epoch,
    cursor,
    best_loss,
    cumulative_tokens,
    get_parameters,
    save_weights,
    save_checkpoint,
    best_filename,
    extra_log_fields,
):
    """Run the shared training loop without changing task-specific setup."""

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

        batch_cursor = cursor if epoch == start_epoch else 0

        if epoch == start_epoch and batch_cursor > 0:
            # Recreating an iterator during resume must not
            # advance the saved DataLoader generator state.
            generator_state = generator.get_state()
            it = iter(train_loader)
            generator.set_state(generator_state)
        else:
            it = iter(train_loader)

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

            grad_norm = optimization_step(
                get_parameters(),
                optimizer,
                scheduler
            )

            torch.cuda.synchronize()

            elapsed = time.perf_counter() - start

            step += 1
            cumulative_tokens += supervised

            record = {
                "step": step,
                **extra_log_fields,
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

                    save_weights(best_filename)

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

    return step, best_loss, cumulative_tokens
