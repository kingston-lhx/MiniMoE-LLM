import pytest
import torch

from minimoe.infer.engine import load

from minimoe.peft.lora import (
    LoRALinear,
    inject_lora,
    merge_lora,
)

from minimoe.peft.checkpoint import (
    save_adapter,
    load_adapter,
    adapter_state_dict,
    file_sha256,
)

pytestmark = [
    pytest.mark.cpu,
    pytest.mark.integration,
]

CONFIG = {
    "target": "attention_expert",
    "rank": 8,
    "alpha": 16,
    "dropout": 0.0,
    "train_router": False,
}


@pytest.fixture
def adapter_case(tiny_checkpoint, tmp_path):
    model = load(str(tiny_checkpoint), "cpu")

    inject_lora(model, **CONFIG)

    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, LoRALinear):
                module.lora_B.normal_(0, 0.01)

    path = tmp_path / "adapter.pt"

    count = save_adapter(
        model,
        path,
        tiny_checkpoint,
        **CONFIG,
    )

    return model.eval(), path, count


def test_adapter_metadata(
    adapter_case, tiny_checkpoint
):
    model, path, count = adapter_case

    state = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    assert state["format"] == "minimoe_lora_v1"
    assert state["config"] == CONFIG

    assert state["base_model_sha256"] == file_sha256(
        tiny_checkpoint
    )

    assert count == state["trainable_parameters"]

    assert count == sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert not path.with_suffix(".pt.tmp").exists()


def test_adapter_roundtrip(
    adapter_case, tiny_checkpoint, tiny_batch
):
    original, path, _ = adapter_case

    restored = load(
        str(tiny_checkpoint), "cpu"
    )

    config = load_adapter(
        restored,
        path,
        tiny_checkpoint,
    )

    assert config == CONFIG

    a = adapter_state_dict(original)
    b = adapter_state_dict(restored)

    assert a.keys() == b.keys()

    for name in a:
        assert torch.equal(a[name], b[name])

    x = tiny_batch["input_ids"]

    with torch.no_grad():
        torch.testing.assert_close(
            original(x)["logits"],
            restored(x)["logits"],
            atol=1e-6,
            rtol=1e-5,
        )


def test_wrong_base_model(
    adapter_case, tiny_checkpoint, tmp_path
):
    _, path, _ = adapter_case

    restored = load(
        str(tiny_checkpoint), "cpu"
    )

    wrong_base = tmp_path / "wrong_base.pt"
    wrong_base.write_bytes(b"incorrect base model")

    with pytest.raises(
        ValueError,
        match="Base model fingerprint mismatch",
    ):
        load_adapter(
            restored, path, wrong_base,
        )


@pytest.mark.parametrize(
    "corruption,message",
    [
        ("format", "Invalid adapter format"),
        ("name", "Adapter parameter names mismatch"),
        ("shape", "Shape mismatch"),
        ("nan", "Non-finite weights"),
    ],
)
def test_corrupted_adapter_rejected(
    adapter_case,
    tiny_checkpoint,
    corruption,
    message,
):
    _, path, _ = adapter_case

    state = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    weights = state["adapter"]
    name = next(iter(weights))

    if corruption == "format":
        state["format"] = "invalid"

    elif corruption == "name":
        weights.pop(name)

    elif corruption == "shape":
        weights[name] = torch.zeros(1)

    elif corruption == "nan":
        weights[name].fill_(float("nan"))

    torch.save(state, path)

    restored = load(
        str(tiny_checkpoint), "cpu"
    )

    with pytest.raises(ValueError, match=message):
        load_adapter(
            restored,
            path,
            tiny_checkpoint,
        )


def test_merged_adapter_save_rejected(
    adapter_case, tiny_checkpoint, tmp_path
):
    model, _, _ = adapter_case

    merge_lora(model)

    with pytest.raises(
        RuntimeError,
        match="Unmerge adapters before saving",
    ):
        save_adapter(
            model,
            tmp_path / "merged.pt",
            tiny_checkpoint,
            **CONFIG,
        )
