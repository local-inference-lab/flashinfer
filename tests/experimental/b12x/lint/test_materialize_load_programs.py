"""AST guard requiring every b12x Plan._materialize callback to load compiled programs.

Stdlib-only: runs in the b12x lint CI job without torch or CUDA.

Every Plan, PreparationPlan, or custom_plan construction under
flashinfer/experimental/b12x/ must either call ``load_programs(...)`` in its
materialization callback (or a same-file helper it calls) or appear in the
verified delegation allowlist below. PreparationSession._instantiate must also
structurally invoke ``load_materialized_programs(...)`` and verify zero
unloaded retained programs before leaving materialization/bind.
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
B12X_ROOT = REPO_ROOT / "flashinfer/experimental/b12x"

# Tight allowlist for Plan._materialize sites that delegate to a verified
# cross-module helper calling load_programs(...) rather than calling it inline:
# - comm/pcie/_collective_tuning.py: lambda delegates to native(config)._materialize(...).
# - gemm/_preparation.py: materialize delegates to _lib/dense_gemm/preparation._materialize_dense.
_ALLOWED_DELEGATING_MATERIALIZE = frozenset(
    {
        ("comm/pcie/_collective_tuning.py", "plan.<lambda>"),
        ("gemm/_preparation.py", "plan.materialize"),
    }
)


def _callee_name(callee: ast.expr) -> str | None:
    if isinstance(callee, ast.Name):
        return callee.id
    if isinstance(callee, ast.Attribute):
        return callee.attr
    return None


def _iter_direct_calls(node: ast.AST):
    """Yield ast.Call nodes directly inside ``node``, skipping nested defs/classes/lambdas."""
    if isinstance(node, ast.Call):
        yield node
    for child in ast.iter_child_nodes(node):
        if isinstance(
            child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            continue
        yield from _iter_direct_calls(child)


def _find_plan_materialize_missing_load_programs(
    tree: ast.AST, label: str
) -> tuple[list[str], int]:
    """Find Plan._materialize callbacks that do not reach load_programs(...)."""
    by_scope: dict[tuple[tuple[str, ...], str], tuple[str, ast.AST]] = {}
    by_name: dict[str, list[tuple[str, ast.AST]]] = {}
    enclosing_params: dict[tuple[str, ...], set[str]] = {}
    registrations: list[tuple[tuple[str, ...], ast.Call, str, ast.expr]] = []

    def _collect(node: ast.AST, scope: tuple[str, ...]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            qualname = ".".join((*scope, node.name))
            by_scope[(scope, node.name)] = (qualname, node)
            by_name.setdefault(node.name, []).append((qualname, node))
            next_scope = (*scope, node.name)
            params = {
                arg.arg
                for arg in (
                    *node.args.posonlyargs,
                    *node.args.args,
                    *node.args.kwonlyargs,
                )
            }
            if node.args.vararg is not None:
                params.add(node.args.vararg.arg)
            if node.args.kwarg is not None:
                params.add(node.args.kwarg.arg)
            enclosing_params[next_scope] = enclosing_params.get(scope, set()) | params
            for child in ast.iter_child_nodes(node):
                _collect(child, next_scope)
            return
        if isinstance(node, ast.ClassDef):
            next_scope = (*scope, node.name)
            for child in ast.iter_child_nodes(node):
                _collect(child, next_scope)
            return
        if isinstance(node, ast.Call):
            cname = _callee_name(node.func)
            kw_arg = (
                "_materialize"
                if cname in ("Plan", "PreparationPlan")
                else ("materialize" if cname == "custom_plan" else None)
            )
            if kw_arg is not None:
                for kw in node.keywords:
                    if kw.arg == kw_arg:
                        registrations.append((scope, node, kw_arg, kw.value))
        for child in ast.iter_child_nodes(node):
            _collect(child, scope)

    _collect(tree, ())

    def _resolve_target(scope: tuple[str, ...], name: str) -> list[tuple[str, ast.AST]]:
        cur = scope
        while True:
            hit = by_scope.get((cur, name))
            if hit is not None:
                return [hit]
            if not cur:
                break
            cur = cur[:-1]
        return by_name.get(name, [])

    def _calls_load_programs(root: ast.AST, root_scope: tuple[str, ...]) -> bool:
        visited: set[int] = set()

        def _visit(node: ast.AST, scope: tuple[str, ...]) -> bool:
            if id(node) in visited:
                return False
            visited.add(id(node))
            for call in _iter_direct_calls(node):
                cname = _callee_name(call.func)
                if cname == "load_programs":
                    return True
                if isinstance(call.func, ast.Name):
                    for qname, helper_node in _resolve_target(scope, call.func.id):
                        helper_scope = (
                            tuple(qname.split("."))
                            if isinstance(
                                helper_node, (ast.FunctionDef, ast.AsyncFunctionDef)
                            )
                            else scope
                        )
                        if _visit(helper_node, helper_scope):
                            return True
            return False

        return _visit(root, root_scope)

    violations: list[str] = []
    checked = 0
    for scope, call_node, kw_arg, expr in registrations:
        if (
            label == "preparation/types.py"
            and scope == ("custom_plan",)
            and isinstance(expr, ast.Name)
            and expr.id in enclosing_params.get(scope, set())
        ):
            continue
        checked += 1
        targets: list[tuple[str, ast.AST, tuple[str, ...]]] = []
        if isinstance(expr, ast.Name):
            for qname, fn_node in _resolve_target(scope, expr.id):
                fn_scope = tuple(qname.split("."))
                targets.append((qname, fn_node, fn_scope))
            if not targets:
                violations.append(
                    f"{label}:{call_node.lineno} ({kw_arg}={expr.id}): "
                    "unresolved materialization callback"
                )
                continue
        elif isinstance(expr, ast.Lambda):
            qname = ".".join((*scope, "<lambda>"))
            targets.append((qname, expr.body, scope))
        elif (
            isinstance(expr, ast.Call)
            and _callee_name(expr.func) == "partial"
            and expr.args
            and isinstance(expr.args[0], ast.Name)
        ):
            for qname, fn_node in _resolve_target(scope, expr.args[0].id):
                fn_scope = tuple(qname.split("."))
                targets.append((qname, fn_node, fn_scope))
            if not targets:
                violations.append(
                    f"{label}:{call_node.lineno} ({kw_arg}={ast.unparse(expr)}): "
                    "unresolved partial materialization callback"
                )
                continue
        else:
            violations.append(
                f"{label}:{call_node.lineno} ({kw_arg}={ast.unparse(expr)}): "
                "unrecognized materialization callback expression"
            )
            continue

        for qname, target_node, target_scope in targets:
            if (label, qname) in _ALLOWED_DELEGATING_MATERIALIZE:
                continue
            if not _calls_load_programs(target_node, target_scope):
                violations.append(
                    f"{label}:{call_node.lineno} ({qname}): "
                    "Plan._materialize callback does not invoke load_programs(...)"
                )

    return violations, checked


def _registered_ops() -> tuple[tuple[str, ...], dict[str, str]]:
    api_tree = ast.parse(
        (B12X_ROOT / "_api.py").read_text(encoding="utf-8"),
        filename=str(B12X_ROOT / "_api.py"),
    )
    ops: tuple[str, ...] = ()
    overrides: dict[str, str] = {}
    for node in api_tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == "_OPS" and node.value is not None:
                ops = tuple(ast.literal_eval(node.value))
            elif node.target.id == "_OP_MODULE_OVERRIDES" and node.value is not None:
                overrides = dict(ast.literal_eval(node.value))
    assert ops, "failed to parse _OPS from b12x/_api.py"
    return ops, overrides


def test_every_b12x_plan_materialize_calls_load_programs():
    violations: list[str] = []
    total_sites = 0
    for path in sorted(B12X_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = str(path.relative_to(B12X_ROOT))
        found, count = _find_plan_materialize_missing_load_programs(tree, rel)
        violations.extend(found)
        total_sites += count
    assert total_sites >= 70, (
        f"expected >= 70 Plan._materialize sites, found {total_sites}"
    )
    assert violations == [], (
        "Every b12x Plan._materialize callback must invoke load_programs(...) "
        "before returning materialized state:\n" + "\n".join(violations)
    )


def test_every_registered_b12x_op_package_passes_load_programs_ast_guard():
    ops, overrides = _registered_ops()
    checked_ops: set[str] = set()
    violations: list[str] = []
    for qualname in ops:
        module_rel = overrides.get(qualname, qualname).replace(".", "/")
        pkg_dir = B12X_ROOT / module_rel
        assert pkg_dir.is_dir(), (
            f"missing op package directory for {qualname}: {pkg_dir}"
        )
        checked_ops.add(qualname)
        for path in sorted(pkg_dir.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            rel = str(path.relative_to(B12X_ROOT))
            found, _ = _find_plan_materialize_missing_load_programs(tree, rel)
            violations.extend(found)
    assert len(checked_ops) >= 40
    assert violations == [], "\n".join(violations)


def test_preparation_session_structurally_loads_materialized_programs():
    session_path = B12X_ROOT / "preparation/session.py"
    tree = ast.parse(
        session_path.read_text(encoding="utf-8"), filename=str(session_path)
    )
    instantiate = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_instantiate"
    )
    called_names = [
        _callee_name(node.func)
        for node in ast.walk(instantiate)
        if isinstance(node, ast.Call)
    ]
    assert "_materialize" in called_names
    assert called_names.count("load_materialized_programs") >= 2
    assert "unloaded_retained_programs" in called_names


def test_detector_rejects_materialize_without_load_programs_and_allows_valid_patterns():
    bad_fn = ast.parse(
        "def make():\n"
        "    def materialize(sel, dev):\n"
        "        p = compile_it(dev)\n"
        "        return State(p)\n"
        "    return Plan(_materialize=materialize)\n"
    )
    found, count = _find_plan_materialize_missing_load_programs(bad_fn, "synthetic.py")
    assert count == 1 and len(found) == 1

    bad_lambda = ast.parse(
        "def make():\n"
        "    return Plan(_materialize=lambda sel, dev: State(compile_it(dev)))\n"
    )
    found, count = _find_plan_materialize_missing_load_programs(
        bad_lambda, "synthetic.py"
    )
    assert count == 1 and len(found) == 1

    bad_partial = ast.parse(
        "from functools import partial\n"
        "def _mat(q, sel, dev):\n"
        "    return State(compile_it(q, dev))\n"
        "def make(q):\n"
        "    return Plan(_materialize=partial(_mat, q))\n"
    )
    found, count = _find_plan_materialize_missing_load_programs(
        bad_partial, "synthetic.py"
    )
    assert count == 1 and len(found) == 1

    good_fn = ast.parse(
        "def make():\n"
        "    def materialize(sel, dev):\n"
        "        p = compile_it(dev)\n"
        "        load_programs(p)\n"
        "        return State(p)\n"
        "    return Plan(_materialize=materialize)\n"
    )
    found, count = _find_plan_materialize_missing_load_programs(good_fn, "synthetic.py")
    assert count == 1 and found == []

    good_helper = ast.parse(
        "def _finish(p):\n"
        "    load_programs(p)\n"
        "    return State(p)\n"
        "def make():\n"
        "    return custom_plan(materialize=lambda sel, dev: _finish(compile_it(dev)))\n"
    )
    found, count = _find_plan_materialize_missing_load_programs(
        good_helper, "synthetic.py"
    )
    assert count == 1 and found == []

    good_outer_nested_helper = ast.parse(
        "def _outer(p):\n"
        "    def _inner(x):\n"
        "        load_programs(x)\n"
        "    _inner(p)\n"
        "    return State(p)\n"
        "def make():\n"
        "    def _inner(x):\n"
        "        return x\n"
        "    def materialize(sel, dev):\n"
        "        return _outer(compile_it(dev))\n"
        "    return Plan(_materialize=materialize)\n"
    )
    found, count = _find_plan_materialize_missing_load_programs(
        good_outer_nested_helper, "synthetic.py"
    )
    assert count == 1 and found == []
