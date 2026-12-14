import pytest
import torch

from minimoe.models.transformer import LM

pytestmark = [
    pytest.mark.cpu,
    pytest.mark.integration,
]


@pytest.mark.parametrize("moe", [False, True])
@pytest.mark.parametrize("backend", ["manual", "sdpa"])
@torch.no_grad()
def test_kv_cache_equivalence(
    tiny_config,
    seed_all,
    moe,
    backend,
):
    seed_all(42)

    tiny_config.moe = moe
    tiny_config.backend = backend

    model = LM(tiny_config).eval()

    x = torch.randint(0, 128, (2, 16))

    full = model(x)["logits"]

    first = model(
        x[:, :8],
        cache=True,
    )

    second = model(
        x[:, 8:12],
        past=first["past"],
        cache=True,
    )

    third = model(
        x[:, 12:],
        past=second["past"],
        cache=True,
    )

    cached = torch.cat([
        first["logits"],
        second["logits"],
        third["logits"],
    ], dim=1)

    torch.testing.assert_close(
        full,
        cached,
        atol=2e-6,
        rtol=1e-4,
    )

    assert torch.equal(
        full.argmax(dim=-1),
        cached.argmax(dim=-1),
    )
