"""Backward-compatible import interface."""

import sys
from pathlib import Path
from importlib import import_module

root = str(Path(__file__).resolve().parents[1])
if root not in sys.path:
    sys.path.insert(0, root)

_module = import_module("minimoe.ops.grouped_gemm_backward")
sys.modules[__name__] = _module
