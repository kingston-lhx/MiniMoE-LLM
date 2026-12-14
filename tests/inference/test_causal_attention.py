import pytest
import torch

from minimoe.models.transformer import LM

pytestmark = [
    pytest.mark.cpu,
    pytest.mark.integration,
]


@pytest.mark.parametrize("backend", ["manual", "sdpa"])
@pytest.mark.parametrize("moe", [False, True])
@torch.no_grad()
def test_causal_attention(
    tiny_config,
    seed_all,
    backend,
    moe,
):
    seed_all(42)

    tiny_config.backend = backend
    tiny_config.moe = moe

    model = LM(tiny_config).eval()

    x = torch.randint(0, 128, (2, 16))

    changed = x.clone()
    changed[:, 8:] = (changed[:, 8:] + 1) % 128

    original = model(x)["logits"]
    modified = model(changed)["logits"]

    torch.testing.assert_close(
        original[:, :8],
        modified[:, :8],
        atol=2e-6,
        rtol=1e-4,
    )
