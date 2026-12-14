from contextlib import contextmanager

import torch


@contextmanager
def capture_routes(records, mode="record"):

    original = torch.Tensor.topk
    cursor = 0

    def patched(tensor, *args, **kwargs):

        nonlocal cursor

        values, indices = original(
            tensor, *args, **kwargs
        )

        # 当前测试模型的 MoE Router：
        # [num_tokens, 8]
        if (
            tensor.ndim != 2
            or tensor.size(-1) != 8
        ):
            return values, indices

        if mode == "record":

            records.append({
                "indices": indices.detach().clone(),
                "values": values.detach().clone()
            })

            return values, indices

        assert cursor < len(records)

        record = records[cursor]
        cursor += 1

        ref_idx = record["indices"]

        assert ref_idx.shape == indices.shape

        natural_set = indices.sort(dim=-1).values
        reference_set = ref_idx.sort(dim=-1).values

        changed = (
            natural_set != reference_set
        ).any(dim=-1)

        print({
            "layer": cursor-1,
            "tokens": indices.size(0),
            "changed_tokens": changed.sum().item(),
            "changed_ratio": changed.float().mean().item(),
            "mode": mode
        }, flush=True)

        if mode == "observe":

            return values, indices

        if mode == "fixed_indices":

            return tensor.gather(-1, ref_idx), ref_idx

        if mode == "fixed_weights":

            ref_values = record["values"]

            current_values = tensor.gather(-1, ref_idx)

            fixed_values = ref_values + (
                current_values - current_values.detach()
            )

            return fixed_values, ref_idx

        raise ValueError(mode)

    torch.Tensor.topk = patched

    try:

        yield

        if mode != "record":

            assert cursor == len(records)

    finally:

        torch.Tensor.topk = original
