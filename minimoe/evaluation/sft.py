import json
import math
import time
import argparse
import torch

from pathlib import Path
from torch.utils.data import DataLoader, Subset

from minimoe.infer.engine import load

from minimoe.data_pipeline.sft import (
    PretokenizedSFTDataset,
    SFTCollator
)


@torch.inference_mode()
def evaluate(model, loader):

    total_loss = 0.0
    supervised = 0
    valid = 0
    allocated = 0

    torch.cuda.synchronize()
    start = time.perf_counter()

    for batch in loader:

        x = batch["input_ids"].cuda()
        y = batch["labels"].cuda()
        mask = batch["attention_mask"].cuda()

        n = (y != -100).sum().item()

        with torch.autocast(
            "cuda",
            dtype=torch.bfloat16
        ):

            r = model(
                x,
                y,
                attention_mask=mask
            )

        total_loss += r["ce"].item() * n
        supervised += n
        valid += mask.sum().item()
        allocated += x.numel()

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    loss = total_loss / supervised

    return {
        "loss": loss,
        "ppl": math.exp(loss),
        "samples": len(loader.dataset),
        "supervised_tokens": supervised,
        "valid_tokens": valid,
        "padding_ratio": 1-valid/allocated,
        "elapsed_seconds": elapsed,
        "tokens_per_sec": valid/elapsed
    }


def main():

    p = argparse.ArgumentParser()

    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--raw", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--batch", type=int, default=8)

    a = p.parse_args()

    model = load(
        a.model,
        "cuda",
        precision="fp32"
    )

    ds = PretokenizedSFTDataset(
        a.data,
        "test"
    )

    with open(
        Path(a.raw)/"test.jsonl",
        encoding="utf8"
    ) as f:

        rows = [
            json.loads(line)
            for line in f
        ]

    assert len(rows) == len(ds)

    groups = {
        "overall": list(range(len(ds))),
        "zh": [
            i for i,r in enumerate(rows)
            if r["language"] == "zh"
        ],
        "en": [
            i for i,r in enumerate(rows)
            if r["language"] == "en"
        ]
    }

    result = {}

    for name, indices in groups.items():

        loader = DataLoader(
            Subset(ds, indices),
            batch_size=a.batch,
            shuffle=False,
            collate_fn=SFTCollator(
                ds.pad,
                context=ds.context
            )
        )

        result[name] = evaluate(
            model,
            loader
        )

        print(
            name,
            json.dumps(result[name]),
            flush=True
        )

    assert (
        result["overall"]["supervised_tokens"]
        == result["zh"]["supervised_tokens"]
        + result["en"]["supervised_tokens"]
    )

    path = Path(a.output)
    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    path.write_text(
        json.dumps(result, indent=2)
    )


if __name__ == "__main__":
    main()
