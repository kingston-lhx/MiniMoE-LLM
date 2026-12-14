import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

src = ROOT / "minimoe/test_fixed_route.py"
dst = ROOT / "tests/kernels/test_fixed_route.py"

assert not dst.exists(), dst

source = src.read_text()
tree = ast.parse(source)

module_map = {
    "route_diagnostic": "minimoe.route_diagnostic",
    "model": "minimoe.models.transformer",
    "lora": "minimoe.peft.lora",
    "moe_grouped": "minimoe.backends.grouped",
}

imports = []
definitions = []

for node in tree.body:

    if isinstance(node, ast.Import):

        if all(alias.name == "os" for alias in node.names):
            continue

        imports.append(ast.unparse(node))

    elif isinstance(node, ast.ImportFrom):

        if node.module in module_map:
            node.module = module_map[node.module]

        imports.append(ast.unparse(node))

    elif isinstance(node, ast.FunctionDef):

        if node.name == "test":

            node.name = "_run_case"

            node.args.args.append(
                ast.arg(arg="route_mode")
            )

            for child in ast.walk(node):

                if (
                    isinstance(child, ast.Name)
                    and child.id == "ROUTE_MODE"
                ):
                    child.id = "route_mode"

        definitions.append(ast.unparse(node))

    elif isinstance(node, ast.Assign):

        assert any(
            isinstance(target, ast.Name)
            and target.id == "ROUTE_MODE"
            for target in node.targets
        )

    elif isinstance(node, ast.Expr):
        continue

    else:
        raise RuntimeError(
            f"Unexpected node: {type(node).__name__}"
        )

output = "import pytest\n"
output += "\n".join(imports)
output += "\n\n"
output += "pytestmark = [pytest.mark.cuda, pytest.mark.triton]\n\n"
output += "\n\n".join(definitions)

output += '''

@pytest.mark.parametrize("route_mode", [
    "observe",
    "fixed_indices",
    "fixed_weights",
])
def test_fixed_route(route_mode):

    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable")

    _run_case(
        "attention_expert",
        "bf16",
        route_mode,
    )
'''

ast.parse(output)
dst.write_text(output)

print("Fixed Route migration: PASS")
