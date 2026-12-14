import argparse

import pytest

from minimoe.training.config import (
    add_common_arguments,
    add_lora_arguments,
    validate_common_config,
)

pytestmark = pytest.mark.cpu

REQUIRED = [
    "--init", "model.pt",
    "--data", "dataset",
    "--tokenizer", "tokenizer.json",
    "--out", "output",
]


@pytest.mark.parametrize(
    "default_lr,use_lora,expected_count",
    [
        (2e-5, False, 18),
        (2e-4, True, 25),
    ],
)
def test_default_arguments(
    default_lr,
    use_lora,
    expected_count,
):
    parser = argparse.ArgumentParser()

    add_common_arguments(
        parser,
        default_lr=default_lr,
    )

    if use_lora:
        add_lora_arguments(parser)

    args = parser.parse_args(REQUIRED)

    assert args.lr == default_lr
    assert len(vars(args)) == expected_count
    assert args.epochs == 2
    assert args.batch == 4
    assert args.accum == 4
    assert args.precision == "bf16"

    validate_common_config(args)

    if use_lora:
        assert args.rank == 8
        assert args.alpha == 16
        assert args.moe_backend == "loop"
        assert args.router_fp32 is False


@pytest.mark.parametrize(
    "field",
    [
        "epochs",
        "batch",
        "accum",
        "eval_interval",
        "resume_interval",
        "keep_checkpoints",
    ],
)
def test_invalid_arguments(field):

    parser = argparse.ArgumentParser()

    add_common_arguments(
        parser,
        default_lr=2e-5,
    )

    args = parser.parse_args(REQUIRED)

    setattr(args, field, 0)

    with pytest.raises(AssertionError):
        validate_common_config(args)


def test_namespace_compatibility():

    parser = argparse.ArgumentParser()

    add_common_arguments(
        parser,
        default_lr=2e-5,
    )

    args = parser.parse_args(REQUIRED)

    args.total_steps = 2308
    args.data_fingerprint = {"test": "sha256"}

    assert vars(args)["total_steps"] == 2308
    assert vars(args)["data_fingerprint"] == {
        "test": "sha256"
    }
