import argparse
import json
from pathlib import Path
from dataclasses import asdict

import torch

from minimoe.infer.engine import load
from minimoe.utils.checkpoint import atomic_save

from minimoe.peft.lora import (
    merge_and_unload,
    parameter_statistics,
    LoRALinear
)

from minimoe.peft.checkpoint import (
    load_adapter,
    file_sha256
)


def main():

    p = argparse.ArgumentParser()

    p.add_argument("--base", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--output", required=True)

    a = p.parse_args()

    torch.manual_seed(42)

    model = load(
        a.base,
        "cuda",
        precision="fp32"
    )

    config = load_adapter(
        model,
        a.adapter,
        a.base
    )

    model.eval()

    stats = parameter_statistics(model)

    print("LoRA config:", config)
    print("Parameter statistics:", stats)

    ids = torch.randint(
        0,
        model.c.vocab_size,
        (2, 128),
        device="cuda"
    )

    with torch.no_grad():
        before = model(ids)["logits"].clone()

    model = merge_and_unload(model)

    assert not any(
        isinstance(m, LoRALinear)
        for m in model.modules()
    )

    with torch.no_grad():
        after = model(ids)["logits"]

    diff = (before-after).abs()

    max_error = diff.max().item()
    mean_error = diff.mean().item()

    agreement = (
        before.argmax(-1) == after.argmax(-1)
    ).float().mean().item()

    print("Merge maximum error:", max_error)
    print("Merge mean error:", mean_error)
    print("Top-1 agreement:", agreement)

    assert torch.allclose(
        before,
        after,
        atol=1e-3,
        rtol=1e-3
    )

    output = Path(a.output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    atomic_save({
        "config": asdict(model.c),
        "model": model.state_dict()
    }, output)

    result = {
        "lora_config": config,
        "base_sha256": file_sha256(a.base),
        "adapter_sha256": file_sha256(a.adapter),
        "max_error": max_error,
        "mean_error": mean_error,
        "top1_agreement": agreement,
        "parameters": sum(
            p.numel() for p in model.parameters()
        ),
        "merged_model_mib":
            output.stat().st_size / 1024**2
    }

    output.with_suffix(".json").write_text(
        json.dumps(result, indent=2)
    )

    print(json.dumps(result, indent=2))

    print("LoRA merge and export: PASS")


if __name__ == "__main__":
    main()
