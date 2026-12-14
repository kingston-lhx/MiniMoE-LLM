import pytest
import torch

pytestmark = [
    pytest.mark.cpu,
    pytest.mark.integration,
]


def test_tiny_model_forward(tiny_model, tiny_batch):

    result = tiny_model(
        tiny_batch["input_ids"],
        tiny_batch["labels"],
        attention_mask=tiny_batch["attention_mask"],
    )

    assert result["logits"].shape == (2, 16, 128)
    assert torch.isfinite(result["loss"])


def test_tiny_model_backward(tiny_model, tiny_batch):

    result = tiny_model(
        tiny_batch["input_ids"],
        tiny_batch["labels"],
        attention_mask=tiny_batch["attention_mask"],
    )

    result["loss"].backward()

    gradients = [
        p.grad
        for p in tiny_model.parameters()
        if p.grad is not None
    ]

    assert gradients
    assert all(torch.isfinite(g).all() for g in gradients)


def test_tiny_checkpoint(tiny_checkpoint, tiny_model):

    state = torch.load(
        tiny_checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    assert state["config"]["vocab_size"] == 128

    expected = tiny_model.state_dict()

    assert state["model"].keys() == expected.keys()

    for name, tensor in expected.items():
        assert torch.equal(state["model"][name], tensor)
