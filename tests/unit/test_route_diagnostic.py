import pytest
import torch

from minimoe.route_diagnostic import capture_routes

pytestmark = pytest.mark.cpu


def test_topk_restored_after_success():

    original = torch.Tensor.topk

    with capture_routes([], "record"):
        assert torch.Tensor.topk is not original

    assert torch.Tensor.topk is original


def test_topk_restored_after_exception():

    original = torch.Tensor.topk

    with pytest.raises(RuntimeError):
        with capture_routes([], "record"):
            raise RuntimeError("Simulated failure")

    assert torch.Tensor.topk is original


def test_route_recording():

    torch.manual_seed(42)

    x = torch.randn(16, 8)
    records = []

    expected = x.topk(2, dim=-1)

    with capture_routes(records, "record"):
        actual = x.topk(2, dim=-1)

    assert len(records) == 1

    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])

    assert torch.equal(
        records[0]["indices"],
        expected[1],
    )

    assert torch.equal(
        records[0]["values"],
        expected[0],
    )
