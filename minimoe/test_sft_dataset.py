import json
import torch

from pathlib import Path
from torch.utils.data import DataLoader
from sft_dataset import (
    SFTDataset,
    SFTCollator,
    LengthBucketSampler
)

root = Path("data/sft_raw_pilot")

tokenizer = "data/processed/pretrain_1b/tokenizer.json"

meta = json.loads(
    (root/"meta.json").read_text()
)

for split in ["train", "val", "test"]:

    ds = SFTDataset(
        root/f"{split}.jsonl",
        tokenizer
    )

    supervised = sum(
        sum(t != -100 for t in s["labels"])
        for s in ds
    )

    assert len(ds) == meta["statistics"][split]["samples"]

    assert supervised == (
        meta["statistics"][split]["assistant_tokens"]
    )

    print(
        split,
        "samples:", len(ds),
        "supervised tokens:", supervised,
        "PASS"
    )

ds = SFTDataset(
    root/"train.jsonl",
    tokenizer
)

collator = SFTCollator(ds.pad)

sampler = LengthBucketSampler(
    ds.lengths,
    batch_size=8
)

loaders = {
    "Random batching": DataLoader(
        ds,
        batch_size=8,
        shuffle=True,
        generator=torch.Generator().manual_seed(42),
        collate_fn=collator
    ),

    "Length bucketing": DataLoader(
        ds,
        batch_sampler=sampler,
        collate_fn=collator
    )
}

for name, loader in loaders.items():

    allocated = 0
    valid = 0
    supervised = 0

    for batch in loader:

        x = batch["input_ids"]
        y = batch["labels"]
        mask = batch["attention_mask"]

        assert x.shape == y.shape == mask.shape
        assert x.shape[1] <= 1024

        assert torch.all(y[~mask] == -100)

        allocated += x.numel()
        valid += mask.sum().item()
        supervised += (y != -100).sum().item()

    assert supervised == 485501

    print("\nStrategy:", name)
    print("Allocated tokens:", allocated)
    print("Valid input tokens:", valid)
    print("Supervised tokens:", supervised)
    print("Padding ratio:", 1-valid/allocated)
    print("Token utilization:", valid/allocated)

indices = [
    i for batch in sampler for i in batch
]

assert sorted(indices) == list(range(len(ds)))

print("\nAll SFT Dataset checks passed.")
