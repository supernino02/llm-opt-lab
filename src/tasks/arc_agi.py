'''ARC-AGI task data and a bounded exact code-generation evaluator.'''

from __future__ import annotations

import ast
import json
import os
import re
import resource
import subprocess
import sys
from typing import Any, Dict

from src.core.catalog import register_reward


_CODE_BLOCK_RE = re.compile(r"```(?:python|py)\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_BOARD_MAX_CELLS = 900
_CHILD_TIMEOUT_SECONDS = 3
_CHILD_MEMORY_BYTES = 512 * 1024 * 1024
_ALLOWED_METHODS = frozenset({"append", "clear", "copy", "count", "extend", "index", "pop", "reverse", "sort"})
_SAFE_BUILTINS = frozenset({
    "abs", "all", "any", "bool", "enumerate", "filter", "float", "int",
    "len", "list", "map", "max", "min", "range", "reversed", "round",
    "set", "sorted", "sum", "tuple", "zip",
})

_CHILD_SCRIPT = r'''
import json
import sys

safe_builtins = {
    name: getattr(__import__("builtins"), name)
    for name in (
        "abs", "all", "any", "bool", "enumerate", "filter", "float", "int",
        "len", "list", "map", "max", "min", "range", "reversed", "round",
        "set", "sorted", "sum", "tuple", "zip",
    )
}
payload = json.load(sys.stdin)
namespace = {"__builtins__": safe_builtins}
exec(payload["code"], namespace, namespace)
transform = namespace.get("transform")
if not callable(transform):
    raise ValueError("the program must define transform(grid)")
outputs = []
for grid in payload["inputs"]:
    outputs.append(transform(grid))
sys.stdout.write(json.dumps({"outputs": outputs}, separators=(",", ":")))
'''




def _validate_grid(value: Any, *, name: str) -> list[list[int]]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{name} must be a nonempty rectangular grid")
    width = None
    grid: list[list[int]] = []
    for row_index, row in enumerate(value):
        if not isinstance(row, (list, tuple)) or not row:
            raise ValueError(f"{name} row {row_index} must be nonempty")
        width = width or len(row)
        if len(row) != width:
            raise ValueError(f"{name} must be rectangular")
        if len(grid) * width > _BOARD_MAX_CELLS:
            raise ValueError(f"{name} exceeds the grid size limit")
        parsed_row = []
        for column_index, cell in enumerate(row):
            if isinstance(cell, bool) or not isinstance(cell, int) or not 0 <= cell <= 9:
                raise ValueError(
                    f"{name}[{row_index}][{column_index}] must be an integer from 0 to 9"
                )
            parsed_row.append(int(cell))
        grid.append(parsed_row)
    return grid






def _extract_program(output: str) -> str | None:
    if not isinstance(output, str):
        return None
    blocks = _CODE_BLOCK_RE.findall(output)
    if len(blocks) != 1:
        return None
    code = blocks[0].strip()
    return code or None


class _ProgramPolicy(ast.NodeVisitor):
    '''Reject imports, reflective access, and unavailable calls before execution.'''

    def __init__(self, function_names: set[str]):
        self.function_names = function_names

    def visit_Import(self, node):
        raise ValueError("imports are not allowed")

    visit_ImportFrom = visit_Import

    def visit_Attribute(self, node: ast.Attribute):
        if node.attr.startswith("_") or node.attr not in _ALLOWED_METHODS:
            raise ValueError("attribute access is not allowed")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name):
        if node.id.startswith("__"):
            raise ValueError("dunder names are not allowed")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call):
        if isinstance(node.func, ast.Name):
            if node.func.id not in _SAFE_BUILTINS and node.func.id not in self.function_names:
                raise ValueError(f"call to {node.func.id!r} is not allowed")
        elif isinstance(node.func, ast.Attribute):
            if node.func.attr not in _ALLOWED_METHODS:
                raise ValueError("method call is not allowed")
        else:
            raise ValueError("dynamic call is not allowed")
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef):
        if node.decorator_list:
            raise ValueError("decorators are not allowed")
        if node.name.startswith("_"):
            raise ValueError("private functions are not allowed")
        if node.name == "transform" and len(node.args.args) != 1:
            raise ValueError("transform must accept exactly one argument")
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node):
        raise ValueError("async functions are not allowed")

    def visit_ClassDef(self, node):
        raise ValueError("classes are not allowed")

    def visit_Global(self, node):
        raise ValueError("global declarations are not allowed")

    def visit_Nonlocal(self, node):
        raise ValueError("nonlocal declarations are not allowed")


def _validate_program(code: str) -> None:
    tree = ast.parse(code, mode="exec")
    function_names = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    if "transform" not in function_names:
        raise ValueError("the program must define transform(grid)")
    _ProgramPolicy(function_names).visit(tree)
    compile(tree, "<arc_agi_transform>", "exec")


def _limit_child_resources() -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (_CHILD_TIMEOUT_SECONDS, _CHILD_TIMEOUT_SECONDS))
    resource.setrlimit(resource.RLIMIT_AS, (_CHILD_MEMORY_BYTES, _CHILD_MEMORY_BYTES))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))


def _run_program(code: str, inputs: list[list[list[int]]]) -> list[Any] | None:
    payload = json.dumps({"code": code, "inputs": inputs}, separators=(",", ":"))
    try:
        completed = subprocess.run(
            [sys.executable, "-I", "-S", "-c", _CHILD_SCRIPT],
            input=payload,
            text=True,
            capture_output=True,
            timeout=_CHILD_TIMEOUT_SECONDS + 1,
            start_new_session=True,
            preexec_fn=_limit_child_resources if os.name == "posix" else None,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0 or len(completed.stdout) > 2_000_000:
        return None
    try:
        parsed = json.loads(completed.stdout)
    except (TypeError, ValueError):
        return None
    outputs = parsed.get("outputs") if isinstance(parsed, dict) else None
    return outputs if isinstance(outputs, list) and len(outputs) == len(inputs) else None




@register_reward("arc_agi_correctness", execution="sandbox_required")
def arc_agi_correctness(
    data_source: str, solution_str: str, ground_truth: Dict[str, Any],
    extra_info: Dict[str, Any] | None = None,
) -> float:
    code = _extract_program(solution_str)
    _validate_program(code)

    demonstrations = ground_truth["demonstrations"]
    test_inputs = ground_truth["test_inputs"]
    test_outputs = ground_truth["test_outputs"]

    inputs = [pair["input"] for pair in demonstrations] + list(test_inputs)
    outputs = _run_program(code, inputs)
    if outputs is None:
        raise RuntimeError("ARC-AGI program execution failed.")

    expected = [pair["output"] for pair in demonstrations] + list(test_outputs)
    if len(outputs) != len(expected):
        raise ValueError("ARC-AGI program returned the wrong number of outputs.")

    for predicted, oracle in zip(outputs, expected):
        if _validate_grid(predicted, name="program output") != oracle:
            return 0.0

    return 1.0

