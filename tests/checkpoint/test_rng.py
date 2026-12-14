import random

import numpy as np
import pytest
import torch

from minimoe.utils.checkpoint import (
    get_rng_state,
    restore_rng_state,
)

pytestmark = pytest.mark.cpu


@pytest.fixture
def rng_state():
    original = get_rng_state()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    try:
        yield get_rng_state()
    finally:
        restore_rng_state(original)


def test_python_rng_restore(rng_state):

    expected = [random.random() for _ in range(32)]

    restore_rng_state(rng_state)

    actual = [random.random() for _ in range(32)]

    assert expected == actual


def test_numpy_rng_restore(rng_state):

    expected = np.random.rand(32)

    restore_rng_state(rng_state)

    actual = np.random.rand(32)

    np.testing.assert_array_equal(expected, actual)


def test_torch_rng_restore(rng_state):

    expected = torch.randn(32)

    restore_rng_state(rng_state)

    actual = torch.randn(32)

    assert torch.equal(expected, actual)


def test_combined_rng_restore(rng_state):

    def generate():
        return (
            random.random(),
            np.random.rand(16),
            torch.randn(16),
        )

    a = generate()

    restore_rng_state(rng_state)

    b = generate()

    assert a[0] == b[0]
    np.testing.assert_array_equal(a[1], b[1])
    assert torch.equal(a[2], b[2])
