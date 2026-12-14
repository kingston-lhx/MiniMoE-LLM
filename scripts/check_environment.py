import sys
from importlib.metadata import version

EXPECTED = {
    "torch": "2.5.1+cu124",
    "triton": "3.1.0",
    "numpy": "2.1.3",
    "tokenizers": "0.21.0",
    "datasets": "3.2.0",
    "huggingface_hub": "0.36.2",
    "pyarrow": "26.0.1",
    "tensorboard": "2.18.0",
    "tqdm": "4.67.1",
}

errors = []

print("Python:", sys.version.split()[0])

for name, expected in EXPECTED.items():
    try:
        actual = version(name)
        status = "PASS" if actual == expected else "MISMATCH"

        print(
            f"{name:<20} "
            f"{actual:<20} "
            f"{status}"
        )

        if actual != expected:
            errors.append(name)

    except Exception:
        print(f"{name:<20} MISSING")
        errors.append(name)

import torch

print("\nCUDA available:", torch.cuda.is_available())
print("PyTorch CUDA:", torch.version.cuda)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("BF16 supported:", torch.cuda.is_bf16_supported())
    print("Compute capability:", torch.cuda.get_device_capability(0))

print("\nDependency mismatches:", len(errors))

if errors:
    sys.exit(1)

print("Environment version check: PASS")
