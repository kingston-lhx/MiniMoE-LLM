"""Backward-compatible entry point for the unified LoRA trainer."""

import sys
from importlib import import_module

if __name__ == "__main__":
    from minimoe.training.lora import main
    main()
else:
    _module = import_module("minimoe.training.lora")
    sys.modules[__name__] = _module
