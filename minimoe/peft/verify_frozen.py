import hashlib
import torch


@torch.no_grad()
def frozen_parameter_hashes(model):

    result = {}

    for name, param in model.named_parameters():

        if param.requires_grad:
            continue

        value = (
            param.detach()
            .cpu()
            .contiguous()
            .view(torch.uint8)
            .numpy()
        )

        result[name] = hashlib.sha256(
            value.tobytes()
        ).hexdigest()

    return result


def verify_frozen_parameters(before, after):

    assert set(before) == set(after)

    changed = [
        name for name in before
        if before[name] != after[name]
    ]

    if changed:
        raise RuntimeError(
            f"Frozen parameters changed: {changed}"
        )

    print(
        f"Frozen parameter integrity: PASS "
        f"({len(before)} tensors)"
    )
