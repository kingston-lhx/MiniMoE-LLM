import copy

from argparse import Namespace
from dataclasses import asdict

import pytest
import torch

from minimoe.peft.lora import inject_lora

from minimoe.utils import checkpoint as full_checkpoint
from minimoe.peft import resume as lora_checkpoint

from minimoe.training.optimizer import (
    build_optimizer,
    build_scheduler,
    build_scaler,
    optimization_step,
)

pytestmark = [
    pytest.mark.cpu,
    pytest.mark.integration,
]


def build_components(model):

    params = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    optimizer = build_optimizer(
        params,
        lr=1e-3,
        weight_decay=0.01,
    )

    scheduler = build_scheduler(
        optimizer,
        total_steps=10,
        warmup_ratio=0.2,
    )

    scaler = build_scaler()

    return optimizer, scheduler, scaler


def train_step(model, batch, optimizer, scheduler):

    result = model(
        batch["input_ids"],
        batch["labels"],
        attention_mask=batch["attention_mask"],
    )

    result["loss"].backward()

    optimization_step(
        [
            p for p in model.parameters()
            if p.requires_grad
        ],
        optimizer,
        scheduler,
    )

    return result["loss"].item()


def assert_state_equal(a, b):

    assert type(a) is type(b)

    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)

    elif isinstance(a, dict):

        assert a.keys() == b.keys()

        for key in a:
            assert_state_equal(a[key], b[key])

    elif isinstance(a, (list, tuple)):

        assert len(a) == len(b)

        for x, y in zip(a, b):
            assert_state_equal(x, y)

    else:
        assert a == b


@pytest.fixture(params=["sft", "lora"])
def training_case(request, tiny_model):

    mode = request.param

    if mode == "lora":

        inject_lora(
            tiny_model,
            target="attention_expert",
            rank=8,
            alpha=16,
        )

    api = (
        full_checkpoint
        if mode == "sft"
        else lora_checkpoint
    )

    return tiny_model, api


def save_state(
    api,
    out,
    model,
    optimizer,
    scheduler,
    scaler,
    step,
    keep=2,
):

    api.save_checkpoint(
        out=out,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        config=asdict(model.c),
        args=Namespace(seed=42),
        step=step,
        epoch=1,
        batch_cursor=step * 2,
        epoch_generator_state=(
            torch.Generator()
            .manual_seed(42)
            .get_state()
        ),
        best_loss=2.5,
        cumulative_tokens=step * 100,
        keep=keep,
    )


def test_training_state_roundtrip(
    training_case,
    tiny_batch,
    tmp_path,
):

    model, api = training_case

    restored = copy.deepcopy(model)

    optimizer, scheduler, scaler = build_components(model)

    for _ in range(5):

        train_step(
            model,
            tiny_batch,
            optimizer,
            scheduler,
        )

    save_state(
        api,
        tmp_path,
        model,
        optimizer,
        scheduler,
        scaler,
        step=5,
    )

    opt2, sched2, scaler2 = build_components(restored)

    state = api.load_checkpoint(
        tmp_path / "latest.pt",
        restored,
        opt2,
        sched2,
        scaler2,
    )

    assert state["step"] == 5
    assert state["epoch"] == 1
    assert state["batch_cursor"] == 10
    assert state["cumulative_tokens"] == 500
    assert state["best_loss"] == 2.5

    assert_state_equal(
        model.state_dict(),
        restored.state_dict(),
    )

    assert_state_equal(
        optimizer.state_dict(),
        opt2.state_dict(),
    )

    assert_state_equal(
        scheduler.state_dict(),
        sched2.state_dict(),
    )

    assert_state_equal(
        scaler.state_dict(),
        scaler2.state_dict(),
    )


def test_checkpoint_rotation(
    training_case,
    tmp_path,
):

    model, api = training_case

    optimizer, scheduler, scaler = build_components(model)

    for step in range(1, 5):

        save_state(
            api,
            tmp_path,
            model,
            optimizer,
            scheduler,
            scaler,
            step=step,
            keep=2,
        )

    assert sorted(
        p.name
        for p in tmp_path.glob("resume_*.pt")
    ) == [
        "resume_00000003.pt",
        "resume_00000004.pt",
    ]

    latest = tmp_path / "latest.pt"

    assert latest.is_symlink()

    assert latest.readlink().name == (
        "resume_00000004.pt"
    )

    assert latest.exists()

    assert not (tmp_path / "latest.tmp").exists()
