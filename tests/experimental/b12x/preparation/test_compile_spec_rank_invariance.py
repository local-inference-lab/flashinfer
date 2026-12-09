"""AST lint ensuring b12x KernelCompileSpec keys remain rank-invariant.

Kernel compile specs key persistent disk caches and cross-rank sharded
compilation. Embedding a process-local CUDA device ordinal (such as ``dev_idx``,
``device_ordinal``, ``tensor.device.index``, or ``torch.cuda.current_device()``)
breaks cache reuse across GPUs of the same architecture.
"""

from __future__ import annotations

import ast
from pathlib import Path

B12X_ROOT = Path(__file__).resolve().parents[4] / "flashinfer" / "experimental" / "b12x"

_SPEC_METHODS = frozenset(
    {
        "from_key",
        "from_facts",
        "from_fields",
        "from_legacy_key",
        "from_legacy_fields",
    }
)

_FORBIDDEN_NAMES = frozenset(
    {
        "dev_idx",
        "device_idx",
        "device_index",
        "device_ordinal",
        "gpu_idx",
        "gpu_index",
        "gpu_ordinal",
        "ordinal",
        "local_rank",
    }
)

_FORBIDDEN_ATTRS = frozenset(
    {
        "device_idx",
        "device_index",
        "device_ordinal",
        "gpu_idx",
        "gpu_index",
        "gpu_ordinal",
        "ordinal",
    }
)

_FORBIDDEN_CALLS = frozenset(
    {
        "current_device",
        "device_index",
        "get_device_ordinal",
    }
)

_IDENTITY_WRAPPERS = frozenset(
    {"int", "str", "bool", "tuple", "list", "dict", "frozenset"}
)


def _is_kernel_compile_spec_call(node: ast.Call) -> bool:
    func = node.func
    if isinstance(func, ast.Name) and func.id == "KernelCompileSpec":
        return True
    if (
        isinstance(func, ast.Attribute)
        and func.attr in _SPEC_METHODS
        and isinstance(func.value, ast.Name)
        and func.value.id == "KernelCompileSpec"
    ):
        return True
    return False


def _is_device_index_attr(node: ast.Attribute) -> bool:
    if node.attr != "index":
        return False
    base = node.value
    if isinstance(base, ast.Name) and base.id in {
        "device",
        "dev",
        "target_device",
        "cuda_device",
    }:
        return True
    if isinstance(base, ast.Attribute) and base.attr == "device":
        return True
    return False


def _const_int(node: ast.AST | None) -> int | None:
    if node is None:
        return None
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and type(node.operand.value) is int
    ):
        return -node.operand.value
    return None


def _resolve_sequence_elements(
    expr: ast.AST,
    bindings: dict[str, list[ast.AST]],
    seen: frozenset[str],
) -> list[ast.AST] | None:
    """Resolve a tuple/list expression to its element ASTs when statically known."""
    if isinstance(expr, (ast.Tuple, ast.List)):
        if any(isinstance(elt, ast.Starred) for elt in expr.elts):
            return None
        return list(expr.elts)
    if isinstance(expr, ast.Name) and expr.id in bindings and expr.id not in seen:
        rhses = bindings[expr.id]
        if len(rhses) == 1:
            return _resolve_sequence_elements(rhses[0], bindings, seen | {expr.id})
    return None


def _find_ordinal_leaks_in_expr(
    expr: ast.AST,
    bindings: dict[str, list[ast.AST]],
    seen: frozenset[str] = frozenset(),
) -> list[str]:
    if isinstance(expr, ast.Name):
        if expr.id in _FORBIDDEN_NAMES:
            return [f"name '{expr.id}'"]
        if expr.id in bindings and expr.id not in seen:
            next_seen = seen | {expr.id}
            leaks: list[str] = []
            for rhs in bindings[expr.id]:
                for sub in _find_ordinal_leaks_in_expr(rhs, bindings, next_seen):
                    leaks.append(f"via '{expr.id}': {sub}")
            return leaks
        return []

    if isinstance(expr, ast.Attribute):
        if expr.attr in _FORBIDDEN_ATTRS:
            return [f"attribute '.{expr.attr}'"]
        if _is_device_index_attr(expr):
            return ["attribute '.device.index'"]
        return []

    if isinstance(expr, ast.Call):
        callee = expr.func
        if isinstance(callee, ast.Name) and callee.id in _FORBIDDEN_CALLS:
            return [f"call '{callee.id}()'"]
        if isinstance(callee, ast.Attribute) and callee.attr in _FORBIDDEN_CALLS:
            return [f"call '.{callee.attr}()'"]
        # Only trace through transparent value-preserving wrappers (e.g., int(dev_idx),
        # tuple(...), dict(...)), not hardware-capability queries such as
        # effective_cooperative_sms(target_device) or sm120_consumer_pdl_enabled(dev).
        if isinstance(callee, ast.Name) and callee.id in _IDENTITY_WRAPPERS:
            leaks = []
            for arg in expr.args:
                leaks.extend(_find_ordinal_leaks_in_expr(arg, bindings, seen))
            for kw in expr.keywords:
                if kw.arg in _FORBIDDEN_NAMES:
                    leaks.append(f"keyword '{kw.arg}='")
                leaks.extend(_find_ordinal_leaks_in_expr(kw.value, bindings, seen))
            return leaks
        return []

    if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
        leaks = []
        for elt in expr.elts:
            inner = elt.value if isinstance(elt, ast.Starred) else elt
            leaks.extend(_find_ordinal_leaks_in_expr(inner, bindings, seen))
        return leaks

    if isinstance(expr, ast.Dict):
        leaks = []
        for key, value in zip(expr.keys, expr.values):
            if (
                isinstance(key, ast.Constant)
                and isinstance(key.value, str)
                and key.value in _FORBIDDEN_NAMES
            ):
                leaks.append(f"dict key {key.value!r}")
            elif key is not None:
                leaks.extend(_find_ordinal_leaks_in_expr(key, bindings, seen))
            leaks.extend(_find_ordinal_leaks_in_expr(value, bindings, seen))
        return leaks

    if isinstance(expr, ast.Subscript):
        if isinstance(expr.slice, ast.Slice):
            seq = _resolve_sequence_elements(expr.value, bindings, seen)
            if seq is not None:
                lo = _const_int(expr.slice.lower)
                hi = _const_int(expr.slice.upper)
                step = _const_int(expr.slice.step)
                if (
                    (expr.slice.lower is None or lo is not None)
                    and (expr.slice.upper is None or hi is not None)
                    and (expr.slice.step is None or step is not None)
                ):
                    leaks = []
                    for elt in seq[slice(lo, hi, step)]:
                        leaks.extend(_find_ordinal_leaks_in_expr(elt, bindings, seen))
                    return leaks
        return _find_ordinal_leaks_in_expr(expr.value, bindings, seen)

    if isinstance(expr, ast.IfExp):
        return _find_ordinal_leaks_in_expr(
            expr.body, bindings, seen
        ) + _find_ordinal_leaks_in_expr(expr.orelse, bindings, seen)

    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        return _find_ordinal_leaks_in_expr(
            expr.left, bindings, seen
        ) + _find_ordinal_leaks_in_expr(expr.right, bindings, seen)

    if isinstance(expr, ast.JoinedStr):
        leaks = []
        for value in expr.values:
            if isinstance(value, ast.FormattedValue):
                leaks.extend(_find_ordinal_leaks_in_expr(value.value, bindings, seen))
        return leaks

    return []


def _collect_local_bindings(
    stmts: list[ast.stmt],
) -> dict[str, list[ast.AST]]:
    bindings: dict[str, list[ast.AST]] = {}

    def _record_target(target: ast.AST, value: ast.AST) -> None:
        if isinstance(target, ast.Name):
            bindings.setdefault(target.id, []).append(value)

    def _visit_block(body: list[ast.stmt]) -> None:
        for stmt in body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    _record_target(target, stmt.value)
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                _record_target(stmt.target, stmt.value)
            for child_attr in ("body", "orelse", "finalbody"):
                child = getattr(stmt, child_attr, None)
                if isinstance(child, list):
                    _visit_block(child)
            if isinstance(stmt, ast.Try):
                for handler in stmt.handlers:
                    _visit_block(handler.body)

    _visit_block(stmts)
    return bindings


def find_device_ordinal_compile_spec_leaks(
    source: str, filename: str = "<string>"
) -> list[str]:
    """Return human-readable violations for device ordinals in KernelCompileSpec calls."""
    tree = ast.parse(source, filename=filename)
    violations: list[str] = []

    def _scan_scope(
        body: list[ast.stmt], outer_bindings: dict[str, list[ast.AST]]
    ) -> None:
        local_bindings = dict(outer_bindings)
        for name, values in _collect_local_bindings(body).items():
            local_bindings[name] = values

        def _walk_node(node: ast.AST) -> None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                for dec in node.decorator_list:
                    _walk_node(dec)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for default in (*node.args.defaults, *node.args.kw_defaults):
                        if default is not None:
                            _walk_node(default)
                _scan_scope(node.body, local_bindings)
                return
            if isinstance(node, ast.Call) and _is_kernel_compile_spec_call(node):
                call_leaks: list[str] = []
                for arg in node.args:
                    call_leaks.extend(_find_ordinal_leaks_in_expr(arg, local_bindings))
                for kw in node.keywords:
                    if kw.arg in _FORBIDDEN_NAMES:
                        call_leaks.append(f"keyword '{kw.arg}='")
                    call_leaks.extend(
                        _find_ordinal_leaks_in_expr(kw.value, local_bindings)
                    )
                if call_leaks:
                    unique = ", ".join(dict.fromkeys(call_leaks))
                    violations.append(f"{filename}:{node.lineno}: {unique}")
            for child in ast.iter_child_nodes(node):
                _walk_node(child)

        for stmt in body:
            _walk_node(stmt)

    _scan_scope(tree.body, {})
    return violations


def test_b12x_kernel_compile_specs_are_rank_invariant() -> None:
    assert B12X_ROOT.is_dir(), f"expected b12x package at {B12X_ROOT}"
    violations: list[str] = []
    scanned = 0
    for path in sorted(B12X_ROOT.rglob("*.py")):
        scanned += 1
        rel = path.relative_to(B12X_ROOT.parent)
        violations.extend(
            find_device_ordinal_compile_spec_leaks(
                path.read_text(encoding="utf-8"), str(rel)
            )
        )
    assert scanned > 50, f"expected to scan b12x tree, only saw {scanned} files"
    assert not violations, (
        "KernelCompileSpec keys must not embed local device ordinals:\n"
        + "\n".join(violations)
    )


def test_lint_catches_direct_and_indirect_device_ordinal_leaks() -> None:
    bad_direct = """
def compile_k(dev_idx, m):
    return KernelCompileSpec.from_key("demo", 1, (dev_idx, m))
"""
    bad_indirect = """
def compile_k(device_ordinal, m):
    key = (int(device_ordinal), m)
    return KernelCompileSpec.from_key("demo", 1, key)
"""
    bad_slice_keeps_ordinal = """
def compile_k(tag, dev_idx, m):
    key = (tag, dev_idx, m)
    return KernelCompileSpec.from_key("demo", 1, key[1:])
"""
    bad_device_index = """
def compile_k(x, m):
    return KernelCompileSpec.from_key("demo", 1, (x.device.index, m))
"""
    bad_current_device = """
def compile_k(m):
    return KernelCompileSpec.from_fields("demo", 1, dev=torch.cuda.current_device(), m=m)
"""
    bad_kwarg = """
def compile_k(m):
    return KernelCompileSpec.from_fields("demo", 1, device_ordinal=0, m=m)
"""
    clean_stripped = """
def compile_k(dev_idx, m):
    use_pdl = sm120_consumer_pdl_enabled(torch.device("cuda", dev_idx))
    spec_key = (int(m), bool(use_pdl))
    cache_key = (dev_idx, *spec_key)
    _ = cache_key
    return KernelCompileSpec.from_key("demo", 1, spec_key)
"""
    clean_sliced = """
def compile_k(device_index, m):
    key = (device_index, m)
    return KernelCompileSpec.from_key("demo", 1, key[1:])
"""
    bad_nested_in_if = """
def outer(dev_idx, m):
    if m > 0:
        def inner():
            key = (dev_idx, m)
            return KernelCompileSpec.from_key("demo", 1, key)
        return inner()
"""
    clean_nested_shadow = """
def outer(dev_idx, m):
    key = (dev_idx, m)
    _ = key
    if m > 0:
        def inner():
            key = (m,)
            return KernelCompileSpec.from_key("demo", 1, key)
        return inner()
"""
    assert find_device_ordinal_compile_spec_leaks(bad_direct)
    assert find_device_ordinal_compile_spec_leaks(bad_indirect)
    assert find_device_ordinal_compile_spec_leaks(bad_slice_keeps_ordinal)
    assert find_device_ordinal_compile_spec_leaks(bad_device_index)
    assert find_device_ordinal_compile_spec_leaks(bad_current_device)
    assert find_device_ordinal_compile_spec_leaks(bad_kwarg)
    assert find_device_ordinal_compile_spec_leaks(bad_nested_in_if)
    assert not find_device_ordinal_compile_spec_leaks(clean_stripped)
    assert not find_device_ordinal_compile_spec_leaks(clean_sliced)
    assert not find_device_ordinal_compile_spec_leaks(clean_nested_shadow)
