import pytest
import torch
import torch.nn.functional as F

pytestmark = [
    pytest.mark.cpu,
    pytest.mark.integration,
]


@torch.no_grad()
def test_padding_mask_equivalence(tiny_model):

    tiny_model.eval()

    x = torch.randint(1, 128, (1, 13))
    y = torch.randint(1, 128, (1, 13))

    mask = torch.ones_like(x, dtype=torch.bool)

    xp = F.pad(x, (0, 19), value=0)
    yp = F.pad(y, (0, 19), value=-100)
    mp = F.pad(mask, (0, 19), value=False)

    a = tiny_model(x, y)

    b = tiny_model(
        x, y,
        attention_mask=mask,
    )

    c = tiny_model(
        xp, yp,
        attention_mask=mp,
    )

    torch.testing.assert_close(
        a["logits"],
        b["logits"],
        atol=1e-4,
        rtol=1e-4,
    )

    torch.testing.assert_close(
        b["logits"],
        c["logits"][:, :13],
        atol=1e-4,
        rtol=1e-4,
    )

    for key in ["ce", "aux", "z_loss", "loss"]:

        torch.testing.assert_close(
            b[key],
            c[key],
            atol=1e-5,
            rtol=1e-4,
        )

    assert len(b["counts"]) == len(c["counts"])

    for r1, r2 in zip(b["counts"], c["counts"]):

        torch.testing.assert_close(
            r1,
            r2,
            atol=1e-6,
            rtol=0,
        )


def test_padding_backward_equivalence(
    tiny_model,
):
    tiny_model.train()

    x = torch.randint(1, 128, (1, 13))
    y = torch.randint(1, 128, (1, 13))

    mask = torch.ones_like(x, dtype=torch.bool)

    def gradients(x, y, mask):

        tiny_model.zero_grad(set_to_none=True)

        result = tiny_model(
            x, y,
            attention_mask=mask,
        )

        result["loss"].backward()

        return {
            name: p.grad.detach().clone()
            for name, p in tiny_model.named_parameters()
            if p.grad is not None
        }

    a = gradients(x, y, mask)

    b = gradients(
        F.pad(x, (0, 19), value=0),
        F.pad(y, (0, 19), value=-100),
        F.pad(mask, (0, 19), value=False),
    )

    assert a
    assert a.keys() == b.keys()

    for name in a:

        assert torch.isfinite(a[name]).all()
        assert torch.isfinite(b[name]).all()

        torch.testing.assert_close(
            a[name],
            b[name],
            atol=1e-5,
            rtol=1e-4,
            msg=name,
        )
