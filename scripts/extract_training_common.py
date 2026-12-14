import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "minimoe/training"

MODULES = [
    "sft.py",
    "lora.py",
    "lora_grouped.py"
]

TARGETS = [
    "append_log",
    "fingerprint",
    "validate"
]

common_path = PACKAGE / "common.py"

assert not common_path.exists(), common_path

sources = {}
functions = {}

for module in MODULES:

    source = (PACKAGE/module).read_text(
        encoding="utf-8"
    )

    sources[module] = source

    functions[module] = {
        node.name: node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef)
    }

# Verify that all implementations are identical.
for name in TARGETS:

    representations = [
        ast.dump(
            functions[module][name],
            include_attributes=False
        )
        for module in MODULES
    ]

    assert len(set(representations)) == 1, name

    print(f"{name}: AST identity PASS")

reference = "lora_grouped.py"

common_source = (
    '"""Shared utilities for SFT and LoRA training."""\n\n'
    'import json\n'
    'import math\n'
    'import hashlib\n'
    'from pathlib import Path\n\n'
    'import torch\n\n\n'
)

for name in TARGETS:

    node = functions[reference][name]

    lines = sources[reference].splitlines()

    start = min(
        [node.lineno] +
        [d.lineno for d in node.decorator_list]
    )

    common_source += "\n".join(
        lines[start-1:node.end_lineno]
    ) + "\n\n\n"

common_source = common_source.rstrip() + "\n"

ast.parse(common_source)

planned = {}

for module in MODULES:

    lines = sources[module].splitlines(
        keepends=True
    )

    nodes = sorted(
        [functions[module][name] for name in TARGETS],
        key=lambda node: node.lineno,
        reverse=True
    )

    for node in nodes:

        start = min(
            [node.lineno] +
            [d.lineno for d in node.decorator_list]
        )

        del lines[start-1:node.end_lineno]

    source = "".join(lines)

    tree = ast.parse(source)

    imports = [
        node for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
    ]

    index = imports[-1].end_lineno

    lines = source.splitlines(keepends=True)

    lines[index:index] = [
        "\n",
        "from minimoe.training.common import (\n",
        "    append_log,\n",
        "    fingerprint,\n",
        "    validate,\n",
        ")\n"
    ]

    updated = "".join(lines)

    ast.parse(updated)

    planned[module] = updated

common_path.write_text(
    common_source,
    encoding="utf-8"
)

print("CREATED:", common_path)

for module, source in planned.items():

    path = PACKAGE/module

    path.write_text(
        source,
        encoding="utf-8"
    )

    print("UPDATED:", path)

print("\nShared training utility extraction: PASS")
