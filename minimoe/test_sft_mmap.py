import time
import random
import numpy as np

from sft_dataset import (
    SFTDataset,
    PretokenizedSFTDataset
)

from torch.utils.data import DataLoader

from sft_dataset import (
    SFTCollator,
    LengthBucketSampler
)

root = "data/processed/sft_v1"

tokenizer = "data/processed/pretrain_1b/tokenizer.json"

rng = random.Random(42)

for split in ["train", "val", "test"]:

    start = time.perf_counter()

    ds = PretokenizedSFTDataset(root, split)

    elapsed = time.perf_counter()-start

    stats = ds.meta["statistics"][split]

    assert ds.ids.dtype == np.uint16
    assert ds.mask.dtype == np.bool_
    assert ds.offsets.dtype == np.int64

    assert int(ds.mask.sum()) == stats["assistant_tokens"]

    assert len(ds.ids) == stats["sequence_tokens"]

    assert ds.ids.max() < ds.meta["vocab_size"]

    print(
        split,
        "samples:", len(ds),
        "load seconds:", elapsed,
        "PASS"
    )

# 使用规模较小的验证集比较新旧加载器

original = SFTDataset(
    "data/sft_raw_50k/val.jsonl",
    tokenizer
)

cached = PretokenizedSFTDataset(
    root, "val"
)

assert len(original) == len(cached)

for i in range(len(original)):

    assert original[i] == cached[i], i

print("Original vs mmap: all validation samples identical")

train = PretokenizedSFTDataset(root, "train")

for i in rng.sample(range(len(train)), 100):

    sample = train[i]

    assert len(sample["input_ids"]) == train.lengths[i]
    assert len(sample["labels"]) == train.lengths[i]

loader = DataLoader(
    train,
    batch_sampler=LengthBucketSampler(
        train.lengths,
        batch_size=8
    ),
    collate_fn=SFTCollator(train.pad)
)

allocated = 0
valid = 0
supervised = 0

start = time.perf_counter()

for batch in loader:

    allocated += batch["input_ids"].numel()

    valid += batch["attention_mask"].sum().item()

    supervised += (
        batch["labels"] != -100
    ).sum().item()

elapsed = time.perf_counter()-start

assert supervised == 16435035

print("Allocated tokens:", allocated)
print("Valid tokens:", valid)
print("Supervised tokens:", supervised)
print("Padding ratio:", 1-valid/allocated)
print("DataLoader seconds:", elapsed)
print("DataLoader tokens/s:", valid/elapsed)

print("All mmap dataset checks passed.")
