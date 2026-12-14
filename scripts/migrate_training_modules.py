import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "minimoe"

MAPPING = {
    "train": "training.pretrain",
    "train_sft": "training.sft",
    "train_lora": "training.lora",
    "train_lora_grouped": "training.lora_grouped",
}

IMPORTS = {
    "model": "models.transformer",
    "checkpoint": "utils.checkpoint",
    "sft_dataset": "data_pipeline.sft",
    "verify_frozen": "peft.verify_frozen",
    "lora_resume": "peft.resume",
    "lora": "peft.lora",
    "lora_checkpoint": "peft.checkpoint",
    "moe_batched": "backends.batched",
    "moe_grouped": "backends.grouped",
    "router_fp32": "backends.router_fp32",
    **MAPPING,
}

planned = []

for old, new in MAPPING.items():

    src = PACKAGE / f"{old}.py"
    dst = PACKAGE.joinpath(
        *new.split(".")
    ).with_suffix(".py")

    assert src.is_file(), f"Missing source: {src}"
    assert not dst.exists(), f"Destination exists: {dst}"

    source = src.read_text(encoding="utf-8")

    changes = 0

    for old_name, new_name in IMPORTS.items():

        source, count = re.subn(
            rf"(?m)^([ \t]*)from {re.escape(old_name)} import\b",
            rf"\1from minimoe.{new_name} import",
            source
        )

        changes += count

    shim = (
        '"""Backward-compatible training entry point."""\n\n'
        'import sys\n'
        'import runpy\n'
        'from pathlib import Path\n'
        'from importlib import import_module\n\n'
        'root = str(Path(__file__).resolve().parents[1])\n'
        'if root not in sys.path:\n'
        '    sys.path.insert(0, root)\n\n'
        'if __name__ == "__main__":\n'
        f'    runpy.run_module("minimoe.{new}", run_name="__main__")\n'
        'else:\n'
        f'    _module = import_module("minimoe.{new}")\n'
        '    sys.modules[__name__] = _module\n'
    )

    ast.parse(source)
    ast.parse(shim)

    planned.append((src, dst, source, shim, changes))

for src, dst, source, shim, changes in planned:

    dst.parent.mkdir(parents=True, exist_ok=True)

    dst.write_text(source, encoding="utf-8")
    src.write_text(shim, encoding="utf-8")

    print(
        f"MIGRATED: {src.name:<25}"
        f" -> {dst.relative_to(PACKAGE)}"
        f" | imports rewritten: {changes}"
    )

print("\nMigrated modules:", len(planned))
print("Training module migration: PASS")
