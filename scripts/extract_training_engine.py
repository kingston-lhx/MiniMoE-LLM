import ast
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "minimoe/training"

sft_path = PACKAGE / "sft.py"
lora_path = PACKAGE / "lora.py"
trainer_path = PACKAGE / "trainer.py"

assert not trainer_path.exists(), trainer_path

sources = {
    "sft": sft_path.read_text(encoding="utf-8"),
    "lora": lora_path.read_text(encoding="utf-8"),
}

START = "    model.train()\n"
END = "        cursor = 0\n"

blocks = {}

# 1. Extract the complete training loops.
for name, source in sources.items():

    assert source.count(START) == 1, name

    start = source.index(START)

    end = source.index(END, start) + len(END)

    blocks[name] = {
        "start": start,
        "end": end,
        "source": source[start:end],
    }

    print(
        f"{name}: extracted "
        f"{len(source[start:end].splitlines())} lines"
    )

# 2. Normalize task-specific differences.

sft_loop = blocks["sft"]["source"]
lora_loop = blocks["lora"]["source"]

lora_normalized = lora_loop.replace(
    "                trainable_params,\n",
    "                model.parameters(),\n",
)

lora_normalized = lora_normalized.replace(
    '                "moe_backend": a.moe_backend,\n',
    "",
)

lora_normalized = lora_normalized.replace(
    '                "router_fp32": a.router_fp32,\n',
    "",
)

lora_normalized = lora_normalized.replace(
    'save_weights("best_adapter.pt")',
    'save_weights("best.pt")',
)

# Reject migration if any unexpected differences remain.

def normalized_ast(source):

    return ast.dump(
        ast.parse(textwrap.dedent(source)),
        include_attributes=False,
    )

assert normalized_ast(sft_loop) == normalized_ast(
    lora_normalized
), "Unexpected differences between training loops"

print("Normalized training loop AST identity: PASS")

# 3. Parameterize the shared implementation.

engine = sft_loop

old = "                model.parameters(),"

assert engine.count(old) == 1

engine = engine.replace(
    old,
    "                get_parameters(),",
    1,
)

old = '                "step": step,\n'

assert engine.count(old) == 1

engine = engine.replace(
    old,
    old + "                **extra_log_fields,\n",
    1,
)

old = 'save_weights("best.pt")'

assert engine.count(old) == 1

engine = engine.replace(
    old,
    "save_weights(best_filename)",
    1,
)

# 4. Build the shared Trainer module.

trainer_source = '''"""Shared token-weighted training engine for SFT and LoRA."""

import time
from itertools import islice
from dataclasses import asdict

import torch

from minimoe.training.common import append_log, validate
from minimoe.training.optimizer import optimization_step


def run_training_loop(
    *,
    model,
    c,
    a,
    device,
    optimizer,
    scheduler,
    scaler,
    train_loader,
    val_loader,
    sampler,
    generator,
    writer,
    out,
    total_steps,
    step,
    start_epoch,
    cursor,
    best_loss,
    cumulative_tokens,
    get_parameters,
    save_weights,
    save_checkpoint,
    best_filename,
    extra_log_fields,
):
    """Run the shared training loop without changing task-specific setup."""

'''

trainer_source += engine

trainer_source += '''
    return step, best_loss, cumulative_tokens
'''

ast.parse(trainer_source)

# 5. Replace the duplicated loops with shared engine calls.

planned = {}

for name, source in sources.items():

    if name == "sft":
        parameters = "model.parameters"
        filename = '"best.pt"'
        extra = "{}"

    else:
        parameters = "lambda: trainable_params"
        filename = '"best_adapter.pt"'
        extra = (
            '{"moe_backend": a.moe_backend, '
            '"router_fp32": a.router_fp32}'
        )

    replacement = f'''    step, best_loss, cumulative_tokens = run_training_loop(
        model=model,
        c=c,
        a=a,
        device=device,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        train_loader=train_loader,
        val_loader=val_loader,
        sampler=sampler,
        generator=generator,
        writer=writer,
        out=out,
        total_steps=total_steps,
        step=step,
        start_epoch=start_epoch,
        cursor=cursor,
        best_loss=best_loss,
        cumulative_tokens=cumulative_tokens,
        get_parameters={parameters},
        save_weights=save_weights,
        save_checkpoint=save_checkpoint,
        best_filename={filename},
        extra_log_fields={extra},
    )
'''

    start = blocks[name]["start"]
    end = blocks[name]["end"]

    updated = (
        source[:start]
        + replacement
        + source[end:]
    )

    marker = "from minimoe.training.common import ("

    assert updated.count(marker) == 1

    updated = updated.replace(
        marker,
        "from minimoe.training.trainer import run_training_loop\n\n"
        + marker,
        1,
    )

    ast.parse(updated)

    planned[name] = updated

# 6. Write only after all checks have passed.

trainer_path.write_text(
    trainer_source,
    encoding="utf-8",
)

print("CREATED:", trainer_path)

for name, source in planned.items():

    path = PACKAGE / f"{name}.py"

    path.write_text(source, encoding="utf-8")

    print("UPDATED:", path)

print("Shared training engine extraction: PASS")
