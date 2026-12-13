"""Print the CPU-registered, enabled, per-commit test files under the given dirs.

Reads the register_cpu_ci(...) markers the same way upstream's CI does (by AST,
without importing the test), so GPU-only tests are left out.
"""

import ast
import sys
from pathlib import Path


def cpu_registered(path: Path) -> bool:
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and getattr(node.func, "id", None) == "register_cpu_ci"
        ):
            continue
        kwargs = {k.arg: k.value for k in node.keywords}
        nightly = kwargs.get("nightly")
        disabled = kwargs.get("disabled")
        if isinstance(nightly, ast.Constant) and nightly.value:
            continue
        if disabled is not None and not (
            isinstance(disabled, ast.Constant) and disabled.value is None
        ):
            continue
        return True
    return False


for d in sys.argv[1:]:
    for f in sorted(Path(d).rglob("test_*.py")):
        if cpu_registered(f):
            print(f)
