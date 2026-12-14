"""Check CPU imports and pytest collection without Triton."""

import importlib
import importlib.abc
import importlib.util
import os
import sys
import traceback

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ["CUDA_VISIBLE_DEVICES"] = ""


class BlockTriton(importlib.abc.MetaPathFinder):

    def find_spec(self, fullname, path=None, target=None):

        if fullname == "triton" or fullname.startswith("triton."):

            raise ModuleNotFoundError(
                f"CPU compatibility check: blocked {fullname}",
                name=fullname,
            )

        return None


sys.meta_path.insert(0, BlockTriton())

original_find_spec = importlib.util.find_spec


def patched_find_spec(name, package=None):

    if name == "triton" or name.startswith("triton."):
        return None

    return original_find_spec(name, package)


importlib.util.find_spec = patched_find_spec

MODULES = [
    "minimoe.models.transformer",
    "minimoe.peft.lora",
    "minimoe.peft.checkpoint",
    "minimoe.peft.resume",
    "minimoe.infer.engine",
    "minimoe.infer.generation",
    "minimoe.infer.sampling",
    "minimoe.data_pipeline.sft",
    "minimoe.training.common",
    "minimoe.training.optimizer",
    "minimoe.training.config",
    "minimoe.training.trainer",
]

failures = []

for name in MODULES:

    try:
        importlib.import_module(name)
        print(f"[PASS] {name}")

    except Exception:

        failures.append(name)
        print(f"[FAIL] {name}")
        traceback.print_exc()

print("\n========== Import Summary ==========")
print(f"Passed: {len(MODULES) - len(failures)}")
print(f"Failed: {len(failures)}")

if failures:
    sys.exit(1)

import pytest

print("\n========== Pytest Collection ==========")

sys.exit(pytest.main([
    "--collect-only",
    "-q",
]))
