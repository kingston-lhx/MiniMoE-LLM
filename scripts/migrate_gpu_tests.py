"""Migrate legacy GPU correctness tests to parameterized pytest."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SRC = ROOT / "minimoe"
DST = ROOT / "tests/kernels"

DST.mkdir(parents=True, exist_ok=True)

MODULE_MAP = {
    "model": "minimoe.models.transformer",
    "lora": "minimoe.peft.lora",
    "moe_batched": "minimoe.backends.batched",
    "moe_grouped": "minimoe.backends.grouped",
    "moe_dispatch": "minimoe.ops.dispatch",
    "grouped_gemm": "minimoe.ops.grouped_gemm",
    "grouped_gemm_backward": "minimoe.ops.grouped_gemm_backward",
    "router_fp32": "minimoe.backends.router_fp32",
}

MODES = ["full", "attention", "attention_expert"]

DISTRIBUTIONS = [
    [1, 0, 0, 1, 0, 0, 0, 0],
    [33, 17, 65, 9, 0, 3, 31, 7],
    [128] * 8,
    [1024, 512, 128, 64, 32, 16, 8, 4],
]

SHAPES = [
    (512, 1536),
    (1536, 512),
    (512, 8),
    (8, 1536),
    (512, 16),
    (16, 1536),
]

NAMES = [
    "batched_moe",
    "moe_dispatch",
    "grouped_gemm",
    "grouped_backward",
    "grouped_moe",
    "grouped_bf16",
    "fp32_router",
]

planned = {}

for name in NAMES:

    path = SRC / f"test_{name}.py"
    source = path.read_text()
    tree = ast.parse(source)

    imports = []
    definitions = []

    for node in tree.body:

        if isinstance(node, ast.Import):

            imports.append(ast.unparse(node))

        elif isinstance(node, ast.ImportFrom):

            if node.module in MODULE_MAP:
                node.module = MODULE_MAP[node.module]

            imports.append(ast.unparse(node))

        elif isinstance(node, ast.FunctionDef):

            if node.name == "main":
                continue

            if node.name == "test":
                node.name = "_run_case"

            definitions.append(ast.unparse(node))

        elif (
            isinstance(node, ast.If)
            and "__main__" in ast.unparse(node.test)
        ):
            continue

        elif isinstance(node, (ast.For, ast.Expr)):
            continue

        else:
            raise RuntimeError(
                f"{name}: unexpected top-level node "
                f"{type(node).__name__}, line {node.lineno}"
            )

    markers = ["pytest.mark.cuda"]

    if name not in ["batched_moe", "moe_dispatch"]:
        markers.append("pytest.mark.triton")

    output = "import pytest\n"
    output += "\n".join(imports)
    output += "\n\n"

    output += f"pytestmark = [{', '.join(markers)}]\n\n"

    output += "\n\n".join(definitions)
    output += "\n\n"

    if name in ["batched_moe", "grouped_moe"]:

        output += f'''
@pytest.mark.parametrize("mode", {MODES!r})
def test_correctness(mode):
    _run_case(mode)
'''

    elif name == "moe_dispatch":

        output += '''
@pytest.mark.parametrize("n,k", [
    (1, 2),
    (128, 1),
    (512, 2),
    (2048, 2),
    (4096, 2),
    (8192, 2),
])
def test_dispatch(n, k):
    _run_case(n, 512, 8, k)
'''

    elif name in ["grouped_gemm", "grouped_backward"]:

        output += f'''
@pytest.mark.parametrize("dtype", [
    torch.float32,
    torch.float16,
    torch.bfloat16,
])
@pytest.mark.parametrize("counts", {DISTRIBUTIONS!r})
@pytest.mark.parametrize("k,n", {SHAPES!r})
def test_correctness(counts, k, n, dtype):

    if dtype == torch.bfloat16:
        if not torch.cuda.is_bf16_supported():
            pytest.skip("BF16 unavailable")

    _run_case(list(counts), k, n, dtype)
'''

    elif name in ["grouped_bf16", "fp32_router"]:

        output += f'''
@pytest.mark.parametrize("precision", ["fp32", "bf16"])
@pytest.mark.parametrize("mode", {MODES!r})
def test_correctness(mode, precision):

    if precision == "bf16":
        if not torch.cuda.is_bf16_supported():
            pytest.skip("BF16 unavailable")

    _run_case(mode, precision)
'''

    ast.parse(output)

    destination = DST / f"test_{name}.py"

    assert not destination.exists(), destination

    planned[destination] = output

for path, output in planned.items():

    path.write_text(output)

    print("MIGRATED:", path)

print("GPU test migration: 7/7 PASS")
