import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "minimoe"

MAPPING = {
    "sft_dataset": "data_pipeline.sft",
    "dedup": "data_pipeline.dedup",
    "prepare_fast": "data_pipeline.pretrain_utils",
    "prepare_sharded": "data_pipeline.pretrain",
    "prepare_test": "data_pipeline.prepare_test",
    "prepare_sft_raw": "data_pipeline.sft_raw",
    "prepare_sft_tokens": "data_pipeline.sft_tokens",
    "verify_sft_data": "data_pipeline.validation",
}

planned = []

for old, new in MAPPING.items():

    src = PACKAGE / f"{old}.py"
    dst = PACKAGE.joinpath(*new.split(".")).with_suffix(".py")

    assert src.is_file(), f"Missing source: {src}"
    assert not dst.exists(), f"Destination exists: {dst}"

    source = src.read_text(encoding="utf-8")

    for old_name, new_name in MAPPING.items():

        source = re.sub(
            rf"(?m)^([ \t]*)from {re.escape(old_name)} import\b",
            rf"\1from minimoe.{new_name} import",
            source
        )

    shim = (
        '"""Backward-compatible module and CLI interface."""\n\n'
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

    planned.append((src, dst, source, shim))

for src, dst, source, shim in planned:

    dst.parent.mkdir(parents=True, exist_ok=True)

    dst.write_text(source, encoding="utf-8")
    src.write_text(shim, encoding="utf-8")

    print(
        f"MIGRATED: {src.name:<30}"
        f" -> {dst.relative_to(PACKAGE)}"
    )

print("\nMigrated modules:", len(planned))
print("Data pipeline migration: PASS")
