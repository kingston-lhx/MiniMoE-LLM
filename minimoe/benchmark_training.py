import argparse
import json
import random
import time
import statistics

from pathlib import Path
from itertools import islice
from contextlib import nullcontext

import numpy as np
import torch

from torch.utils.data import DataLoader
from torch.profiler import (
    profile,
    ProfilerActivity,
    record_function
)

from model import LM, Config
from moe_batched import enable_batched_moe
from moe_grouped import enable_grouped_moe
from router_fp32 import enable_fp32_router
from lora import inject_lora, parameter_statistics

from sft_dataset import (
    PretokenizedSFTDataset,
    SFTCollator,
    LengthBucketSampler
)


def main():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--mode",
        choices=["full", "attention", "attention_expert"],
        required=True
    )

    p.add_argument(
        "--init",
        default="runs/moe_final_1b/best.pt"
    )

    p.add_argument(
        "--data",
        default="data/processed/sft_v1"
    )

    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--profile_steps", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--profile", action="store_true")

    p.add_argument(
        "--backend",
        choices=["sdpa", "manual", "flash"],
        default="sdpa"
    )

    p.add_argument(
        "--moe_backend",
        choices=["loop", "batched", "grouped"],
        default="loop"
    )

    p.add_argument(
        "--router_fp32",
        action="store_true"
    )

    a = p.parse_args()

    assert a.steps > 0
    assert a.warmup >= 0
    assert a.profile_steps > 0

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)

    device = torch.device("cuda")

    out = Path("results/profiling") / (
        (
        f"{a.mode}_{a.backend}_{a.moe_backend}"
        + ("_router_fp32" if a.router_fp32 else "")
    )
    )

    out.mkdir(parents=True, exist_ok=True)

    ck = torch.load(
        a.init,
        map_location="cpu",
        weights_only=True
    )

    c = Config(**ck["config"])
    c.backend = a.backend

    model = LM(c).to(device)
    model.load_state_dict(ck["model"])

    del ck

    if a.mode != "full":
        inject_lora(
            model,
            target=a.mode,
            rank=a.rank,
            alpha=2*a.rank,
            dropout=0.0,
            train_router=False
        )

    if a.moe_backend == "batched":
        count = enable_batched_moe(model)
        assert count == c.layers
        print("Batched MoE layers:", count)

    if a.moe_backend == "grouped":
        count = enable_grouped_moe(model)
        assert count == c.layers
        print("Grouped MoE layers:", count)

    if a.router_fp32:
        count = enable_fp32_router(model)
        assert count == c.layers
        print("FP32 Router layers:", count)

    model.train()

    params = [
        x for x in model.parameters()
        if x.requires_grad
    ]

    stats = parameter_statistics(model)

    optimizer = torch.optim.AdamW(
        params,
        lr=5e-5 if a.mode == "full" else 2e-4,
        weight_decay=0.01
    )

    ds = PretokenizedSFTDataset(
        Path(a.data), "train"
    )

    sampler = LengthBucketSampler(
        ds.lengths,
        batch_size=a.batch,
        bucket_size=256,
        seed=a.seed
    )

    sampler.set_epoch(0)

    loader = DataLoader(
        ds,
        batch_sampler=sampler,
        collate_fn=SFTCollator(
            ds.pad,
            context=c.context
        ),
        generator=torch.Generator().manual_seed(a.seed)
    )

    it = iter(loader)

    def train_step(profiling=False):

        def region(name):
            return (
                record_function(name)
                if profiling else nullcontext()
            )

        start = time.perf_counter()

        with region("DataLoader"):

            batches = list(islice(it, a.accum))

            assert len(batches) == a.accum

            supervised = sum(
                (b["labels"] != -100).sum().item()
                for b in batches
            )

            valid = sum(
                b["attention_mask"].sum().item()
                for b in batches
            )

        optimizer.zero_grad(set_to_none=True)

        route = None

        ce_log = 0.0
        aux_log = 0.0
        z_log = 0.0

        for batch in batches:

            n = (batch["labels"] != -100).sum().item()
            v = batch["attention_mask"].sum().item()

            with region("HostToDevice"):
                x = batch["input_ids"].to(device)
                y = batch["labels"].to(device)
                mask = batch["attention_mask"].to(device)

            with region("Forward"):

                with torch.autocast(
                    "cuda", dtype=torch.bfloat16
                ):

                    r = model(
                        x, y,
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

            with region("FiniteCheck"):

                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite loss")

            with region("Backward"):
                loss.backward()

            with region("Statistics"):

                ce_log += ce.detach().item()
                aux_log += aux.detach().item()
                z_log += z.detach().item()

                if r["counts"]:

                    counts = torch.stack(
                        r["counts"]
                    ).detach() * (v/valid)

                    route = (
                        counts if route is None
                        else route + counts
                    )

            del r, loss, ce, aux, z

        with region("GradientClipping"):

            grad_norm = torch.nn.utils.clip_grad_norm_(
                params,
                1.0,
                error_if_nonfinite=True
            )

        with region("Optimizer"):
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        with region("Synchronize"):
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        return {
            "elapsed_seconds": elapsed,
            "valid_tokens": valid,
            "supervised_tokens": supervised,
            "tokens_per_sec": valid/elapsed,
            "ce": ce_log,
            "aux": aux_log,
            "z_loss": z_log,
            "grad_norm": grad_norm.item(),
            "expert_fraction": (
                route.cpu().tolist()
                if route is not None else None
            )
        }

    print("Mode:", a.mode)
    print("Backend:", a.backend)
    print("Parameters:", stats)

    for i in range(a.warmup):

        r = train_step()

        print(
            f"Warmup {i+1}/{a.warmup}: "
            f"{r['tokens_per_sec']:.2f} tokens/s",
            flush=True
        )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    records = []

    for i in range(a.steps):

        r = train_step()

        records.append(r)

        print(
            f"Benchmark {i+1}/{a.steps}: "
            f"{r['tokens_per_sec']:.2f} tokens/s",
            flush=True
        )

    total_tokens = sum(
        r["valid_tokens"] for r in records
    )

    elapsed = sum(
        r["elapsed_seconds"] for r in records
    )

    summary = {
        "mode": a.mode,
        "backend": a.backend,
        "moe_backend": a.moe_backend,
        "router_fp32": a.router_fp32,
        **stats,
        "steps": a.steps,
        "batch": a.batch,
        "accum": a.accum,
        "total_valid_tokens": total_tokens,
        "elapsed_seconds": elapsed,
        "aggregate_tokens_per_sec":
            total_tokens/elapsed,
        "median_tokens_per_sec": statistics.median(
            r["tokens_per_sec"] for r in records
        ),
        "mean_step_ms":
            elapsed/a.steps*1000,
        "peak_mib":
            torch.cuda.max_memory_allocated()/2**20
    }

    (out/"benchmark.json").write_text(
        json.dumps(summary, indent=2)
    )

    (out/"steps.json").write_text(
        json.dumps(records, indent=2)
    )

    print(json.dumps(summary, indent=2))

    if a.profile:

        with profile(
            activities=[
                ProfilerActivity.CPU,
                ProfilerActivity.CUDA
            ],
            record_shapes=True,
            profile_memory=True,
            with_stack=False
        ) as prof:

            for _ in range(a.profile_steps):
                train_step(profiling=True)
                prof.step()

        prof.export_chrome_trace(
            str(out/"trace.json")
        )

        averages = prof.key_averages()

        cpu_table = averages.table(
            sort_by="self_cpu_time_total",
            row_limit=40
        )

        cuda_table = averages.table(
            sort_by="self_cuda_time_total",
            row_limit=40
        )

        (out/"cpu_profile.txt").write_text(cpu_table)
        (out/"cuda_profile.txt").write_text(cuda_table)

        print("\n===== CPU PROFILE =====")
        print(cpu_table)

        print("\n===== CUDA PROFILE =====")
        print(cuda_table)


if __name__ == "__main__":
    main()
