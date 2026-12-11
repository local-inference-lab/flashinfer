"""Shared stdlib-only AST helper functions for b12x static lint checks."""

from __future__ import annotations

import ast


def call_attr_name(node: ast.Call) -> str | None:
    """Return the unqualified function or attribute name of a call target."""
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def const_str(node: ast.AST | None) -> str | None:
    """Return the string value of an AST string constant, or None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def const_int(node: ast.AST | None) -> int | None:
    """Return the int value of an AST integer constant (excluding bool), or None."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    return None


def resolve_launched_kernel_name(
    launch_call: ast.Call, enclosing_fn: ast.FunctionDef
) -> str | None:
    """Resolve the ``self.<kernel>`` method name invoked by a ``.launch(...)`` call."""
    target = launch_call.func.value  # type: ignore[attr-defined]
    if isinstance(target, ast.Call) and isinstance(target.func, ast.Attribute):
        return target.func.attr
    if isinstance(target, ast.Name):
        for st in ast.walk(enclosing_fn):
            if isinstance(st, ast.Assign):
                for lhs in st.targets:
                    if isinstance(lhs, ast.Name) and lhs.id == target.id:
                        if isinstance(st.value, ast.Call) and isinstance(
                            st.value.func, ast.Attribute
                        ):
                            return st.value.func.attr
    return None
