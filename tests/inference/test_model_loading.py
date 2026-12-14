import pytest
import torch

from minimoe.infer.engine import load

pytestmark = [
    pytest.mark.cpu,
    pytest.mark.integration,
]


@pytest.mark.parametrize("backend", ["manual", "sdpa"])
def test_model_loading(
    tiny_checkpoint,
    tiny_model,
    backend,
):
    restored = load(
        str(tiny_checkpoint),
        device="cpu",
        backend=backend,
        precision="fp32",
        triton=False,
    )

    expected = tiny_model.state_dict()
    actual = restored.state_dict()

    assert expected.keys() == actual.keys()

    for name in expected:
        assert torch.equal(
            expected[name],
            actual[name],
        ), name
