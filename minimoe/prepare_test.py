"""Backward-compatible module and CLI interface."""

import sys
import runpy
from pathlib import Path
from importlib import import_module

root = str(Path(__file__).resolve().parents[1])
if root not in sys.path:
    sys.path.insert(0, root)

if __name__ == "__main__":
    runpy.run_module("minimoe.data_pipeline.prepare_test", run_name="__main__")
else:
    _module = import_module("minimoe.data_pipeline.prepare_test")
    sys.modules[__name__] = _module
