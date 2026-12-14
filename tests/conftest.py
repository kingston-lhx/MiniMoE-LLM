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
