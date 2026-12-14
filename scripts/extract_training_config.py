import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "minimoe/training"

MODULES = {
    "sft.py": "2e-5",
    "lora.py": "2e-4",
}

OLD_VALIDATION = """    assert a.epochs > 0
    assert a.batch > 0
    assert a.accum > 0
    assert a.eval_interval > 0
    assert a.resume_interval > 0
    assert a.keep_checkpoints >= 1"""

planned = {}

for module, default_lr in MODULES.items():

    path = PACKAGE / module
    source = path.read_text(encoding="utf-8")

    # 1. Import shared configuration interfaces.

    marker = "from minimoe.training.common import ("

    assert source.count(marker) == 1

    imports = """from minimoe.training.config import (
    add_common_arguments,
    validate_common_config,
"""

    if module == "lora.py":
        imports += "    add_lora_arguments,\n"

    imports += ")\n\n"

    source = source.replace(
        marker,
        imports + marker,
        1
    )

    # 2. Replace duplicated argparse definitions.

    start_marker = "    p = argparse.ArgumentParser()"
    end_marker = "    a = p.parse_args()"

    assert source.count(start_marker) == 1
    assert source.count(end_marker) == 1

    start = source.index(start_marker)
    end = source.index(end_marker, start)

    replacement = (
        "    p = argparse.ArgumentParser()\n\n"
        f"    add_common_arguments(p, default_lr={default_lr})\n"
    )

    if module == "lora.py":
        replacement += "    add_lora_arguments(p)\n"

    replacement += "\n"

    source = (
        source[:start]
        + replacement
        + source[end:]
    )

    # 3. Extract common configuration validation.

    assert source.count(OLD_VALIDATION) == 1

    source = source.replace(
        OLD_VALIDATION,
        "    validate_common_config(a)",
        1
    )

    ast.parse(source)

    planned[path] = source

# Write only after all source checks have passed.

for path, source in planned.items():

    path.write_text(source, encoding="utf-8")

    print("UPDATED:", path)

print("Training configuration extraction: PASS")
