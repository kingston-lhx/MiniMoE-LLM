import pytest
import torch

from minimoe.utils import checkpoint
from minimoe.utils.checkpoint import atomic_save

pytestmark = pytest.mark.cpu


def test_atomic_save_roundtrip(tmp_path):

    path = tmp_path / "model.pt"

    state = {
        "step": 10,
        "weight": torch.randn(8, 8),
    }

    atomic_save(state, path)

    restored = torch.load(
        path,
        weights_only=True,
    )

    assert restored["step"] == 10

    assert torch.equal(
        restored["weight"],
        state["weight"],
    )

    assert not path.with_suffix(".tmp").exists()


def test_atomic_overwrite(tmp_path):

    path = tmp_path / "model.pt"

    atomic_save({"step": 5}, path)
    atomic_save({"step": 10}, path)

    restored = torch.load(
        path,
        weights_only=True,
    )

    assert restored["step"] == 10


def test_serialization_failure_preserves_checkpoint(
    tmp_path, monkeypatch
):

    path = tmp_path / "model.pt"

    atomic_save({"step": 5}, path)

    original = path.read_bytes()

    def broken_save(state, file):

        file.write(b"partial checkpoint")

        raise OSError("Simulated serialization failure")

    monkeypatch.setattr(
        checkpoint.torch,
        "save",
        broken_save,
    )

    with pytest.raises(OSError):
        atomic_save({"step": 10}, path)

    assert path.read_bytes() == original


def test_replace_failure_preserves_checkpoint(
    tmp_path, monkeypatch
):

    path = tmp_path / "model.pt"

    atomic_save({"step": 5}, path)

    original = path.read_bytes()

    def broken_replace(src, dst):
        raise OSError("Simulated replace failure")

    monkeypatch.setattr(
        checkpoint.os,
        "replace",
        broken_replace,
    )

    with pytest.raises(OSError):
        atomic_save({"step": 10}, path)

    assert path.read_bytes() == original
