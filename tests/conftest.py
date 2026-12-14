"""Shared pytest configuration and hardware requirements."""

import importlib.util
import random

import numpy as np
import pytest
import torch


def pytest_addoption(parser):

    parser.addoption(
        "--run-artifacts",
        action="store_true",
        default=False,
        help="Run tests requiring external training artifacts",
    )

    parser.addoption(
        "--run-slow",
        action="store_true",
        default=False,
        help="Run long-running tests",
    )


def pytest_collection_modifyitems(config, items):

    for item in items:

        if "cuda" in item.keywords:

            if not torch.cuda.is_available():
                item.add_marker(
                    pytest.mark.skip(reason="CUDA unavailable")
                )

        if "triton" in item.keywords:

            if (
                not torch.cuda.is_available()
                or importlib.util.find_spec("triton") is None
            ):
                item.add_marker(
                    pytest.mark.skip(reason="Triton/CUDA unavailable")
                )

        if "artifacts" in item.keywords:

            if not config.getoption("--run-artifacts"):
                item.add_marker(
                    pytest.mark.skip(reason="Requires --run-artifacts")
                )

        if "slow" in item.keywords:

            if not config.getoption("--run-slow"):
                item.add_marker(
                    pytest.mark.skip(reason="Requires --run-slow")
                )


@pytest.fixture
def seed_all():

    def set_seed(seed=42):

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    return set_seed


@pytest.fixture
def tiny_config():
    from minimoe.models.transformer import Config

    return Config(
        vocab_size=128,
        dim=32,
        hidden=64,
        layers=2,
        heads=4,
        kv_heads=2,
        context=64,
        experts=4,
        top_k=2,
        moe=True,
        backend="manual",
    )


@pytest.fixture
def tiny_model(tiny_config, seed_all):
    from minimoe.models.transformer import LM

    seed_all(42)

    return LM(tiny_config)


@pytest.fixture
def tiny_checkpoint(tmp_path, tiny_model, tiny_config):
    from dataclasses import asdict

    path = tmp_path / "base.pt"

    torch.save({
        "config": asdict(tiny_config),
        "model": tiny_model.state_dict(),
    }, path)

    return path


@pytest.fixture
def tiny_batch(seed_all):
    seed_all(42)

    x = torch.randint(0, 128, (2, 16))
    y = torch.randint(0, 128, (2, 16))

    mask = torch.ones_like(x, dtype=torch.bool)

    mask[0, 12:] = False
    y[~mask] = -100

    return {
        "input_ids": x,
        "labels": y,
        "attention_mask": mask,
    }
