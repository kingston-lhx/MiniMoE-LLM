import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "minimoe/training"

grouped_path = PACKAGE / "lora_grouped.py"
lora_path = PACKAGE / "lora.py"

source = grouped_path.read_text(encoding="utf-8")

# 1. Import the backend registry.

marker = "from minimoe.training.common import ("

assert source.count(marker) == 1

source = source.replace(
    marker,
    """from minimoe.backends.registry import (
    SUPPORTED_BACKENDS,
    validate_backend_config,
    configure_backend,
)

""" + marker,
    1
)

# 2. Centralize backend CLI choices.

old = 'choices=["loop", "batched", "grouped"]'

assert source.count(old) == 1

source = source.replace(
    old,
    "choices=SUPPORTED_BACKENDS",
    1
)

# 3. Centralize configuration validation.

start_marker = (
    '    if a.moe_backend != "loop" and a.dropout != 0.0:'
)

end_marker = "    assert a.epochs > 0"

assert source.count(start_marker) == 1
assert source.count(end_marker) == 1

start = source.index(start_marker)
end = source.index(end_marker, start)

source = (
    source[:start]
    + """    try:
        validate_backend_config(
            backend=a.moe_backend,
            dropout=a.dropout,
            deterministic=a.deterministic,
            precision=a.precision,
            router_fp32=a.router_fp32,
        )
    except ValueError as exc:
        p.error(str(exc))

"""
    + source[end:]
)

# 4. Centralize backend activation.

start_marker = (
    "    # Enable compute backends after LoRA injection, "
    "without replacing parameters."
)

end_marker = "    trainable_params = ["

assert source.count(start_marker) == 1
assert source.count(end_marker) == 1

start = source.index(start_marker)
end = source.index(end_marker, start)

source = (
    source[:start]
    + """    # Activate the backend after LoRA injection.
    report = configure_backend(
        model,
        backend=a.moe_backend,
        router_fp32=a.router_fp32,
    )

    print(json.dumps({
        "moe_backend": report.backend,
        "router_fp32": report.router_fp32,
        "precision": a.precision
    }), flush=True)

"""
    + source[end:]
)

# 5. Preserve the old grouped trainer entry point.

shim = '''"""Backward-compatible entry point for the unified LoRA trainer."""

import sys
from importlib import import_module

if __name__ == "__main__":
    from minimoe.training.lora import main
    main()
else:
    _module = import_module("minimoe.training.lora")
    sys.modules[__name__] = _module
'''

# Validate both outputs before writing.

ast.parse(source)
ast.parse(shim)

lora_path.write_text(source, encoding="utf-8")
grouped_path.write_text(shim, encoding="utf-8")

print("Unified LoRA Trainer:", lora_path)
print("Compatibility interface:", grouped_path)
print("LoRA trainer unification: PASS")
