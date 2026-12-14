import ast
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "minimoe"

MAPPING = {
    "kernels": "ops.rmsnorm",
    "grouped_gemm": "ops.grouped_gemm",
    "grouped_gemm_backward": "ops.grouped_gemm_backward",
    "moe_dispatch": "ops.dispatch",
    "moe_batched": "backends.batched",
    "moe_grouped": "backends.grouped",
    "router_fp32": "backends.router_fp32",
    "lora": "peft.lora",
    "lora_checkpoint": "peft.checkpoint",
    "lora_resume": "peft.resume",
    "verify_frozen": "peft.verify_frozen",
}


def sha256(content):
    return hashlib.sha256(content.encode()).hexdigest()


def rewrite_imports(source):
    for old, new in MAPPING.items():
        source = re.sub(
            rf"(?m)^([ \t]*)from {re.escape(old)} import\b",
            rf"\1from minimoe.{new} import",
            source
        )

    return source


planned = []

for old, new in MAPPING.items():

    src = PACKAGE / f"{old}.py"

    dst = PACKAGE.joinpath(
        *new.split(".")
    ).with_suffix(".py")

    assert src.is_file(), f"Missing source: {src}"
    assert not dst.exists(), f"Destination exists: {dst}"

    original = src.read_text(encoding="utf-8")
    migrated = rewrite_imports(original)

    shim = (
        '"""Backward-compatible import interface."""\n\n'
        'import sys\n'
        'from pathlib import Path\n'
        'from importlib import import_module\n\n'
        'root = str(Path(__file__).resolve().parents[1])\n'
        'if root not in sys.path:\n'
        '    sys.path.insert(0, root)\n\n'
        f'_module = import_module("minimoe.{new}")\n'
        'sys.modules[__name__] = _module\n'
    )

    ast.parse(migrated)
    ast.parse(shim)

    planned.append({
        "src": src,
        "dst": dst,
        "original": original,
        "migrated": migrated,
        "shim": shim
    })

manifest = []

for item in planned:

    src = item["src"]
    dst = item["dst"]

    dst.parent.mkdir(parents=True, exist_ok=True)

    dst.write_text(
        item["migrated"],
        encoding="utf-8"
    )

    src.write_text(
        item["shim"],
        encoding="utf-8"
    )

    manifest.append({
        "original": str(src.relative_to(ROOT)),
        "destination": str(dst.relative_to(ROOT)),
        "original_sha256": sha256(item["original"]),
        "migrated_sha256": sha256(item["migrated"])
    })

    print(
        f"MIGRATED: {src.name:<30}"
        f" -> {dst.relative_to(PACKAGE)}"
    )

out = ROOT / "docs" / "core_module_migration.json"

out.write_text(
    json.dumps(manifest, indent=2),
    encoding="utf-8"
)

print("\nMigrated modules:", len(manifest))
print("Compatibility interfaces:", len(manifest))
print("Migration manifest:", out)
print("Core module migration: PASS")
