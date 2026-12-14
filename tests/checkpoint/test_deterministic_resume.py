import hashlib
import json
import os
import subprocess
import sys

from pathlib import Path

import pytest
import torch

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.integration,
]

ROOT = Path(__file__).resolve().parents[2]

TOTAL_STEPS = 10


@pytest.fixture
def training_data(tmp_path):

    root = tmp_path / "data"
    root.mkdir()

    vocab = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "<user>": 3,
        "<assistant>": 4,
        "<unk>": 5,
        "hello": 6,
        "world": 7,
        "question": 8,
        "answer": 9,
    }

    vocab.update({
        f"word{i}": i + 10
        for i in range(20)
    })

    tokenizer = Tokenizer(
        WordLevel(vocab, unk_token="<unk>")
    )

    tokenizer.pre_tokenizer = Whitespace()

    tokenizer_path = root / "tokenizer.json"

    tokenizer.save(str(tokenizer_path))

    rows = []

    for i in range(20):

        user_text = (
            f"question word{i} "
            + "hello " * (i % 5)
        ).strip()

        answer_text = (
            f"answer word{i} "
            + "world " * (i % 4)
        ).strip()

        messages = [
            {
                "role": "user",
                "content": user_text,
            },
            {
                "role": "assistant",
                "content": answer_text,
            },
        ]

        rows.append({"messages": messages})

    for split, samples in [
        ("train", rows),
        ("val", rows[:4]),
    ]:

        with open(root / f"{split}.jsonl", "w") as f:

            for row in samples:
                f.write(json.dumps(row) + "\n")

    meta = {
        "context": 64,
        "vocab_size": tokenizer.get_vocab_size(),
        "tokenizer_sha256": hashlib.sha256(
            tokenizer_path.read_bytes()
        ).hexdigest(),
        "statistics": {},
    }

    for split, samples in [
        ("train", rows),
        ("val", rows[:4]),
    ]:
        sequence_tokens = 0
        assistant_tokens = 0

        for row in samples:
            sequence_tokens += 1

            for message in row["messages"]:
                n = len(tokenizer.encode(
                    message["content"],
                    add_special_tokens=False,
                ).ids)

                if message["role"] == "user":
                    sequence_tokens += n + 1

                elif message["role"] == "assistant":
                    sequence_tokens += n + 2
                    assistant_tokens += n + 1

        meta["statistics"][split] = {
            "samples": len(samples),
            "sequence_tokens": sequence_tokens,
            "assistant_tokens": assistant_tokens,
        }

    (root / "meta.json").write_text(
        json.dumps(meta, indent=2)
    )

    return root, tokenizer_path


def run_training(
    mode,
    checkpoint,
    training_data,
    out,
    stop_after=None,
    resume=None,
):

    data, tokenizer = training_data

    command = [
        sys.executable,
        "-m",
        f"minimoe.training.{mode}",
        "--init", str(checkpoint),
        "--data", str(data),
        "--tokenizer", str(tokenizer),
        "--out", str(out),
        "--epochs", "2",
        "--batch", "2",
        "--accum", "2",
        "--precision", "fp32",
        "--seed", "42",
        "--lr", "0.001",
        "--warmup_ratio", "0.2",
        "--eval_interval", "5",
        "--resume_interval", "5",
        "--keep_checkpoints", "2",
        "--deterministic",
    ]

    if mode == "lora":

        command.extend([
            "--target", "attention_expert",
            "--rank", "8",
            "--alpha", "16",
            "--dropout", "0.0",
            "--moe_backend", "loop",
        ])

    if stop_after is not None:

        command.extend([
            "--stop_after", str(stop_after)
        ])

    if resume is not None:

        command.extend([
            "--resume", str(resume)
        ])

    env = os.environ.copy()

    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["PYTHONPATH"] = str(ROOT)

    result = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )

    assert result.returncode == 0, (
        f"Training failed: {mode}\n"
        f"STDOUT:\n{result.stdout}\n"
        f"STDERR:\n{result.stderr}"
    )


def read_records(path):

    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def assert_exact(a, b, path="root"):

    assert type(a) is type(b), path

    if isinstance(a, torch.Tensor):

        assert torch.equal(a, b), path

    elif isinstance(a, dict):

        assert a.keys() == b.keys(), path

        for key in a:

            assert_exact(
                a[key],
                b[key],
                f"{path}.{key}",
            )

    elif isinstance(a, (tuple, list)):

        assert len(a) == len(b), path

        for i, (x, y) in enumerate(zip(a, b)):

            assert_exact(
                x, y, f"{path}[{i}]"
            )

    else:

        assert a == b, path


@pytest.mark.parametrize("mode", ["sft", "lora"])
@pytest.mark.parametrize("split_step", [3, 5, 7])
def test_deterministic_resume(
    mode,
    split_step,
    tiny_checkpoint,
    training_data,
    tmp_path,
):

    control = tmp_path / "control"
    resumed = tmp_path / "resumed"

    run_training(
        mode,
        tiny_checkpoint,
        training_data,
        control,
    )

    run_training(
        mode,
        tiny_checkpoint,
        training_data,
        resumed,
        stop_after=split_step,
    )

    intermediate = torch.load(
        resumed / "latest.pt",
        map_location="cpu",
        weights_only=False,
    )

    assert intermediate["step"] == split_step

    run_training(
        mode,
        tiny_checkpoint,
        training_data,
        resumed,
        resume=resumed / "latest.pt",
    )

    a = torch.load(
        control / "latest.pt",
        map_location="cpu",
        weights_only=False,
    )

    b = torch.load(
        resumed / "latest.pt",
        map_location="cpu",
        weights_only=False,
    )

    assert a["step"] == b["step"] == TOTAL_STEPS

    state_key = (
        "model" if mode == "sft" else "adapter"
    )

    assert_exact(
        a[state_key], b[state_key], state_key
    )

    for key in [
        "optimizer",
        "scheduler",
        "scaler",
        "epoch",
        "batch_cursor",
        "best_loss",
        "cumulative_tokens",
    ]:

        assert_exact(a[key], b[key], key)

    logs_a = read_records(control / "train.jsonl")
    logs_b = read_records(resumed / "train.jsonl")

    assert [r["step"] for r in logs_a] == (
        list(range(1, TOTAL_STEPS + 1))
    )

    assert [r["step"] for r in logs_b] == (
        list(range(1, TOTAL_STEPS + 1))
    )

    for x, y in zip(logs_a, logs_b):

        for key in [
            "epoch",
            "batch_cursor",
            "ce",
            "aux",
            "z_loss",
            "loss",
            "lr",
            "grad_norm",
            "supervised_tokens",
            "valid_tokens",
            "cumulative_tokens",
            "expert_fraction",
        ]:

            assert_exact(
                x[key],
                y[key],
                f"step={x['step']}.{key}",
            )

    # Report generator state separately to identify
    # discrepancies without conflating them with
    # training parameter differences.

    generator_equal = torch.equal(
        a["epoch_generator_state"],
        b["epoch_generator_state"],
    )

    assert generator_equal, (
        "DataLoader generator state mismatch"
    )

    print(
        f"\nMode: {mode}"
        f"\nSplit step: {split_step}"
        f"\nModel state: EXACT"
        f"\nOptimizer state: EXACT"
        f"\nScheduler state: EXACT"
        f"\nTraining trajectory: EXACT"
        f"\nGenerator state equal: {generator_equal}"
    )
