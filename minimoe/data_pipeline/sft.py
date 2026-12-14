import json
import math
import random

from pathlib import Path

import torch
from torch.utils.data import Dataset, Sampler
from tokenizers import Tokenizer


class SFTDataset(Dataset):

    def __init__(self, path, tokenizer, context=1024):

        self.tok = Tokenizer.from_file(str(tokenizer))
        self.context = context

        self.bos = self.tok.token_to_id("<bos>")
        self.eos = self.tok.token_to_id("<eos>")
        self.pad = self.tok.token_to_id("<pad>")
        self.user = self.tok.token_to_id("<user>")
        self.assistant = self.tok.token_to_id("<assistant>")

        self.samples = []
        self.lengths = []

        with open(path, encoding="utf8") as f:

            for line in f:

                row = json.loads(line)

                sample = self.encode(row["messages"])

                if sample is not None:
                    self.samples.append(sample)
                    self.lengths.append(len(sample["input_ids"]))

        if not self.samples:
            raise ValueError("Empty SFT dataset")

    def encode(self, messages):

        ids = [self.bos]
        labels = [-100]

        for message in messages:

            role = message["role"]

            tokens = self.tok.encode(
                message["content"],
                add_special_tokens=False
            ).ids

            if role == "user":

                ids.extend([self.user] + tokens)
                labels.extend([-100] * (len(tokens) + 1))

            elif role == "assistant":

                ids.extend(
                    [self.assistant] + tokens + [self.eos]
                )

                labels.extend(
                    [-100] + tokens + [self.eos]
                )

            else:
                raise ValueError(f"Unsupported role: {role}")

        if len(ids) > self.context + 1:
            return None

        x = ids[:-1]
        y = labels[1:]

        assert len(x) == len(y)
        assert any(t != -100 for t in y)

        return {
            "input_ids": x,
            "labels": y
        }

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


class SFTCollator:

    def __init__(self, pad_id, context=1024, multiple=8):

        self.pad_id = pad_id
        self.context = context
        self.multiple = multiple

    def __call__(self, batch):

        length = max(
            len(s["input_ids"]) for s in batch
        )

        length = min(
            self.context,
            math.ceil(length / self.multiple) * self.multiple
        )

        x = torch.full(
            (len(batch), length),
            self.pad_id,
            dtype=torch.long
        )

        y = torch.full(
            (len(batch), length),
            -100,
            dtype=torch.long
        )

        mask = torch.zeros(
            (len(batch), length),
            dtype=torch.bool
        )

        for i, sample in enumerate(batch):

            n = len(sample["input_ids"])

            x[i, :n] = torch.tensor(
                sample["input_ids"],
                dtype=torch.long
            )

            y[i, :n] = torch.tensor(
                sample["labels"],
                dtype=torch.long
            )

            mask[i, :n] = True

        return {
            "input_ids": x,
            "labels": y,
            "attention_mask": mask
        }


class LengthBucketSampler(Sampler):

    def __init__(
        self,
        lengths,
        batch_size,
        bucket_size=256,
        seed=42
    ):

        self.lengths = lengths
        self.batch_size = batch_size
        self.bucket_size = bucket_size
        self.seed = seed
        self.epoch = 0

        assert bucket_size >= batch_size
        assert bucket_size % batch_size == 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):

        rng = random.Random(self.seed + self.epoch)

        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)

        batches = []

        for i in range(0, len(indices), self.bucket_size):

            bucket = indices[i:i+self.bucket_size]

            bucket.sort(
                key=lambda j: self.lengths[j]
            )

            for j in range(0, len(bucket), self.batch_size):
                batches.append(
                    bucket[j:j+self.batch_size]
                )

        rng.shuffle(batches)

        yield from batches

    def __len__(self):
        return math.ceil(
            len(self.lengths) / self.batch_size
        )


class PretokenizedSFTDataset(Dataset):

    def __init__(self, path, split):

        import numpy as np

        self.path = Path(path)

        self.meta = json.loads(
            (self.path/"meta.json").read_text()
        )

        self.context = self.meta["context"]
        self.pad = self.meta["pad_id"]

        self.ids = np.load(
            self.path/f"{split}_ids.npy",
            mmap_mode="r"
        )

        self.mask = np.load(
            self.path/f"{split}_mask.npy",
            mmap_mode="r"
        )

        self.offsets = np.load(
            self.path/f"{split}_offsets.npy",
            mmap_mode="r"
        )

        assert len(self.ids) == len(self.mask)
        assert self.offsets[0] == 0
        assert self.offsets[-1] == len(self.ids)

        self.lengths = (
            np.diff(self.offsets)-1
        ).tolist()

        assert len(self.lengths) == (
            self.meta["statistics"][split]["samples"]
        )

        assert min(self.lengths) > 0
        assert max(self.lengths) <= self.context

    def __len__(self):

        return len(self.offsets)-1

    def __getitem__(self, index):

        import numpy as np

        if index < 0:
            index += len(self)

        if not 0 <= index < len(self):
            raise IndexError(index)

        start = int(self.offsets[index])
        end = int(self.offsets[index+1])

        seq = self.ids[start:end].astype(np.int64)

        supervision = self.mask[start:end]

        x = seq[:-1]

        y = np.where(
            supervision[1:],
            seq[1:],
            -100
        )

        return {
            "input_ids": x.tolist(),
            "labels": y.tolist()
        }
