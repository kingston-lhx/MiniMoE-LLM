import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "minimoe/training"

MODULES = {
    "sft.py": "model.parameters()",
    "lora.py": "trainable_params",
}

planned = {}

for module, parameters in MODULES.items():

    path = PACKAGE / module
    source = path.read_text(encoding="utf-8")

    # 1. Import shared optimization utilities.

    marker = "from minimoe.training.common import ("

    assert source.count(marker) == 1

    source = source.replace(
        marker,
        """from minimoe.training.optimizer import (
    build_optimizer,
    build_scheduler,
    build_scaler,
    optimization_step,
)

""" + marker,
        1
    )

    # 2. Replace optimizer and scheduler initialization.

    start_marker = "    optimizer = torch.optim.AdamW("
    end_marker = "    step = 0"

    assert source.count(start_marker) == 1
    assert source.count(end_marker) == 1

    start = source.index(start_marker)
    end = source.index(end_marker, start)

    replacement = f"""    optimizer = build_optimizer(
        {parameters},
        lr=a.lr,
        weight_decay=a.weight_decay
    )

    scheduler = build_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup_ratio=a.warmup_ratio
    )

    scaler = build_scaler()

"""

    source = (
        source[:start]
        + replacement
        + source[end:]
    )

    # 3. Replace the optimization update block.

    old_step = f"""            grad_norm = torch.nn.utils.clip_grad_norm_(
                {parameters},
                1.0,
                error_if_nonfinite=True
            )

            optimizer.step()
            scheduler.step()

            optimizer.zero_grad(set_to_none=True)"""

    new_step = f"""            grad_norm = optimization_step(
                {parameters},
                optimizer,
                scheduler
            )"""

    assert source.count(old_step) == 1, module

    source = source.replace(
        old_step,
        new_step,
        1
    )

    ast.parse(source)

    planned[path] = source

for path, source in planned.items():

    path.write_text(source, encoding="utf-8")

    print("UPDATED:", path)

print("Shared optimizer extraction: PASS")
