"""Static AST lint: enforce CTA-cluster DSMEM synchronization and inline-asm contracts in b12x.

On SM90+ / SM12x hardware, executing a cluster-scoped operation
(``mapa.shared::cluster``, ``ld.shared::cluster``, ``st.shared::cluster``,
``st.async.shared::cluster``) targeting a peer CTA that has not yet entered or
has already exited raises a hardware ``Xid 13 ("CTA Not Present")`` exception.

This stdlib-only AST check enforces across ``flashinfer/experimental/b12x``:
  - Every ``llvm.inline_asm`` containing ``mapa.``, ``shared::cluster``, or
    ``barrier.cluster`` sets ``has_side_effects=True``.
  - Every ``llvm.inline_asm`` performing a cluster shared-memory load, store,
    atomic, reduction, or bulk copy includes a ``~{memory}`` clobber in its
    constraint string.
  - Every CuTe-DSL ``@cute.kernel`` launched with a non-unit ``cluster``
    dimension that performs DSMEM accesses executes an entry cluster barrier
    (``cluster_arrive*`` + ``cluster_wait``, or ``pipeline_init_arrive`` +
    ``pipeline_init_wait``) before its first DSMEM access.
  - Every DSMEM load or store in a clustered kernel is post-dominated by a
    trailing ``cluster_arrive*`` + ``cluster_wait`` before CTA exit, and no
    ``cluster_arrive*`` is left unwaited at exit.
  - No clustered kernel executes an early ``return`` while DSMEM operations or
    cluster arrivals are open, or before a subsequent cluster barrier.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import itertools
from pathlib import Path

from ._ast_helpers import (
    call_attr_name as _call_attr_name,
    const_int as _const_int,
    const_str as _const_str,
    resolve_launched_kernel_name as _resolve_launched_kernel_name,
)

REPO = Path(__file__).resolve().parents[4]
EXP = REPO / "flashinfer/experimental/b12x"

CLUSTER_ARRIVE_NAMES = frozenset(
    {
        "cluster_arrive",
        "cluster_arrive_relaxed",
        "pipeline_init_arrive",
    }
)
CLUSTER_WAIT_NAMES = frozenset(
    {
        "cluster_wait",
        "pipeline_init_wait",
    }
)
CLUSTER_SYNC_NAMES = frozenset({"cluster_sync"})

DSMEM_LOAD_PREFIXES = ("ld_dsm", "_ld_dsm")
DSMEM_WRITE_OR_MAP_NAMES = frozenset(
    {
        "_st_cluster",
        "st_cluster",
        "store_shared_remote",
        "set_block_rank",
        "cluster_reduce",
    }
)

CLUSTER_ASM_TOKENS = ("mapa.", "shared::cluster", "barrier.cluster")
CLUSTER_MEM_ASM_TOKENS = (
    "ld.shared::cluster",
    "st.shared::cluster",
    "st.async.shared::cluster",
    "red.shared::cluster",
    "atom.shared::cluster",
)

POSITIVE_CLUSTER_GUARD_SUBSTRINGS = (
    "self.tiles > 1",
    "self.cluster_size > 1",
    "self.num_splits > 1",
    "self.use_dsmem",
    "self._pairwise",
)
NEGATIVE_CLUSTER_GUARD_SUBSTRINGS = (
    "self.tiles == 1",
    "self.cluster_size == 1",
    "self.num_splits == 1",
    "not self.use_dsmem",
    "not self._pairwise",
)


@dataclass
class _SyncState:
    entry_arrived: bool = False
    entry_synced: bool = False
    unwaited_arrive: tuple[int, str] | None = None
    open_dsmem_load: tuple[int, str] | None = None
    open_dsmem_load_arrived: bool = False
    open_dsmem_write: tuple[int, str] | None = None
    open_dsmem_write_arrived: bool = False
    has_any_dsmem: bool = False
    has_any_cluster_sync: bool = False
    terminated: bool = False

    def clone(self) -> _SyncState:
        return _SyncState(
            entry_arrived=self.entry_arrived,
            entry_synced=self.entry_synced,
            unwaited_arrive=self.unwaited_arrive,
            open_dsmem_load=self.open_dsmem_load,
            open_dsmem_load_arrived=self.open_dsmem_load_arrived,
            open_dsmem_write=self.open_dsmem_write,
            open_dsmem_write_arrived=self.open_dsmem_write_arrived,
            has_any_dsmem=self.has_any_dsmem,
            has_any_cluster_sync=self.has_any_cluster_sync,
            terminated=self.terminated,
        )


def _is_unit_cluster_expr(expr: ast.AST) -> bool:
    if isinstance(expr, (ast.Tuple, ast.List)) and len(expr.elts) == 3:
        return all(_const_int(elt) == 1 for elt in expr.elts)
    return False


def _extract_inline_asm_fields(
    node: ast.Call,
) -> tuple[str | None, str | None, ast.AST | None]:
    """Return ``(asm_string, constraints, has_side_effects_node)`` for ``inline_asm``."""
    asm_node = (
        node.args[2]
        if len(node.args) >= 3
        else next((kw.value for kw in node.keywords if kw.arg == "asm_string"), None)
    )
    constraints_node = (
        node.args[3]
        if len(node.args) >= 4
        else next((kw.value for kw in node.keywords if kw.arg == "constraints"), None)
    )
    side_effects_node = next(
        (kw.value for kw in node.keywords if kw.arg == "has_side_effects"), None
    )
    return _const_str(asm_node), _const_str(constraints_node), side_effects_node


def _is_cluster_mem_asm(asm_str: str) -> bool:
    if any(tok in asm_str for tok in CLUSTER_MEM_ASM_TOKENS):
        return True
    return "shared::cluster" in asm_str and "cp.async.bulk" in asm_str


def scan_source_for_cluster_inline_asm_violations(
    source: str,
    filename: str = "<string>",
    *,
    _tree: ast.AST | None = None,
) -> tuple[int, list[str]]:
    """Verify cluster/DSMEM ``llvm.inline_asm`` side-effect and memory-clobber flags."""
    tree = ast.parse(source, filename=filename) if _tree is None else _tree
    checked = 0
    violations: list[str] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _call_attr_name(node) != "inline_asm":
            continue
        asm_str, constraints_str, side_effects_node = _extract_inline_asm_fields(node)
        if asm_str is None:
            continue
        if not any(tok in asm_str for tok in CLUSTER_ASM_TOKENS):
            continue
        checked += 1
        if not (
            isinstance(side_effects_node, ast.Constant)
            and side_effects_node.value is True
        ):
            violations.append(
                f"{filename}:{node.lineno}: cluster inline_asm must set "
                "has_side_effects=True so LLVM cannot hoist it across cluster barriers"
            )
        if _is_cluster_mem_asm(asm_str):
            if constraints_str is None or "~{memory}" not in constraints_str:
                violations.append(
                    f"{filename}:{node.lineno}: shared::cluster memory inline_asm "
                    "must include '~{memory}' in constraints"
                )

    return checked, violations


def _classify_cluster_mode_guard(test: ast.AST) -> str | None:
    """Classify compile-time cluster-mode ``if`` tests as ``'positive'`` or ``'negative'``."""
    src = ast.unparse(test)
    if "const_expr(" not in src:
        return None
    if any(tok in src for tok in NEGATIVE_CLUSTER_GUARD_SUBSTRINGS):
        return "negative"
    if any(tok in src for tok in POSITIVE_CLUSTER_GUARD_SUBSTRINGS):
        return "positive"
    return None


def _extract_const_expr_bool_guard(test: ast.AST) -> tuple[str, bool] | None:
    """Extract ``(flag_name, expected_bool)`` from ``[cutlass.]const_expr([not] flag)``."""
    if not isinstance(test, ast.Call) or _call_attr_name(test) != "const_expr":
        return None
    if len(test.args) != 1 or test.keywords:
        return None
    expr = test.args[0]
    if (
        isinstance(expr, ast.UnaryOp)
        and isinstance(expr.op, ast.Not)
        and isinstance(expr.operand, (ast.Attribute, ast.Name))
    ):
        return (ast.unparse(expr.operand), False)
    if isinstance(expr, (ast.Attribute, ast.Name)):
        return (ast.unparse(expr), True)
    return None


def _collect_cluster_const_flags(
    stmts: list[ast.stmt],
    methods: dict[str, ast.FunctionDef],
    seen: set[str] | None = None,
) -> list[str]:
    """Collect compile-time boolean ``const_expr`` flags guarding cluster/DSMEM ops."""
    if seen is None:
        seen = set()
    flags: set[str] = set()

    def _visit(stmt_list: list[ast.stmt]) -> None:
        for st in stmt_list:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(st, ast.If):
                if _classify_cluster_mode_guard(st.test) is None:
                    guard = _extract_const_expr_bool_guard(st.test)
                    if guard is not None and _stmts_contain_cluster_activity(
                        [*st.body, *st.orelse], methods, seen
                    ):
                        flags.add(guard[0])
                _visit(st.body)
                _visit(st.orelse)
                continue
            for attr in ("body", "orelse", "finalbody"):
                child = getattr(st, attr, None)
                if isinstance(child, list):
                    _visit(child)
            for node in ast.walk(st):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "self"
                ):
                    helper = methods.get(node.func.attr)
                    if helper is not None and helper.name not in seen:
                        flags.update(
                            _collect_cluster_const_flags(
                                helper.body, methods, seen | {helper.name}
                            )
                        )

    _visit(stmts)
    return sorted(flags)[:4]


def _is_cluster_arrive_call(node: ast.Call) -> bool:
    name = _call_attr_name(node)
    if name in CLUSTER_ARRIVE_NAMES:
        return True
    if name == "inline_asm":
        asm_str, _, _ = _extract_inline_asm_fields(node)
        return asm_str is not None and "barrier.cluster.arrive" in asm_str
    return False


def _is_cluster_wait_call(node: ast.Call) -> bool:
    name = _call_attr_name(node)
    if name in CLUSTER_WAIT_NAMES:
        return True
    if name == "inline_asm":
        asm_str, _, _ = _extract_inline_asm_fields(node)
        return asm_str is not None and "barrier.cluster.wait" in asm_str
    return False


def _is_cluster_sync_call(node: ast.Call) -> bool:
    return _call_attr_name(node) in CLUSTER_SYNC_NAMES


def _classify_dsmem_call(node: ast.Call) -> tuple[str, str] | None:
    """Return ``('load' | 'write', desc)`` if ``node`` performs a DSMEM operation."""
    name = _call_attr_name(node) or ""
    if name.startswith(DSMEM_LOAD_PREFIXES):
        return ("load", name)
    if name in DSMEM_WRITE_OR_MAP_NAMES:
        return ("write", name)
    if name == "inline_asm":
        asm_str, _, _ = _extract_inline_asm_fields(node)
        if asm_str is not None:
            if "ld.shared::cluster" in asm_str:
                return ("load", "ld.shared::cluster")
            if any(
                tok in asm_str
                for tok in (
                    "st.shared::cluster",
                    "st.async.shared::cluster",
                    "red.shared::cluster",
                    "atom.shared::cluster",
                    "mapa.",
                )
            ):
                return ("write", "shared::cluster")
    return None


def _stmts_contain_cluster_activity(
    stmts: list[ast.stmt],
    methods: dict[str, ast.FunctionDef],
    seen: set[str] | None = None,
) -> bool:
    if seen is None:
        seen = set()
    for st in stmts:
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for node in ast.walk(st):
            if not isinstance(node, ast.Call):
                continue
            if (
                _is_cluster_arrive_call(node)
                or _is_cluster_wait_call(node)
                or _is_cluster_sync_call(node)
                or _classify_dsmem_call(node) is not None
            ):
                return True
            if (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "self"
            ):
                helper = methods.get(node.func.attr)
                if helper is not None and helper.name not in seen:
                    next_seen = seen | {helper.name}
                    if _stmts_contain_cluster_activity(helper.body, methods, next_seen):
                        return True
    return False


def _is_pipelined_loop_wait_guard(stmt: ast.stmt, loop_var: str) -> bool:
    if not isinstance(stmt, ast.If) or stmt.orelse:
        return False
    test_src = ast.unparse(stmt.test)
    if f"const_expr({loop_var} > 0)" not in test_src:
        return False
    return any(
        isinstance(sub, ast.Call) and _is_cluster_wait_call(sub)
        for sub in ast.walk(stmt)
    )


def _is_pipelined_loop_arrive_guard(stmt: ast.stmt, loop_var: str) -> bool:
    if not isinstance(stmt, ast.If) or stmt.orelse:
        return False
    test_src = ast.unparse(stmt.test)
    if "const_expr(" not in test_src or f"{loop_var} + 1 <" not in test_src:
        return False
    return any(
        isinstance(sub, ast.Call) and _is_cluster_arrive_call(sub)
        for sub in ast.walk(stmt)
    )


def _merge_states(a: _SyncState, b: _SyncState) -> _SyncState:
    if a.terminated and b.terminated:
        res = a.clone()
        res.has_any_dsmem = a.has_any_dsmem or b.has_any_dsmem
        res.has_any_cluster_sync = a.has_any_cluster_sync or b.has_any_cluster_sync
        return res
    if a.terminated:
        res = b.clone()
        res.has_any_dsmem = a.has_any_dsmem or b.has_any_dsmem
        res.has_any_cluster_sync = a.has_any_cluster_sync or b.has_any_cluster_sync
        return res
    if b.terminated:
        res = a.clone()
        res.has_any_dsmem = a.has_any_dsmem or b.has_any_dsmem
        res.has_any_cluster_sync = a.has_any_cluster_sync or b.has_any_cluster_sync
        return res

    open_load = a.open_dsmem_load or b.open_dsmem_load
    if a.open_dsmem_load and b.open_dsmem_load:
        load_arrived = a.open_dsmem_load_arrived and b.open_dsmem_load_arrived
    elif a.open_dsmem_load:
        load_arrived = a.open_dsmem_load_arrived
    elif b.open_dsmem_load:
        load_arrived = b.open_dsmem_load_arrived
    else:
        load_arrived = False

    open_write = a.open_dsmem_write or b.open_dsmem_write
    if a.open_dsmem_write and b.open_dsmem_write:
        write_arrived = a.open_dsmem_write_arrived and b.open_dsmem_write_arrived
    elif a.open_dsmem_write:
        write_arrived = a.open_dsmem_write_arrived
    elif b.open_dsmem_write:
        write_arrived = b.open_dsmem_write_arrived
    else:
        write_arrived = False

    return _SyncState(
        entry_arrived=a.entry_arrived and b.entry_arrived,
        entry_synced=a.entry_synced and b.entry_synced,
        unwaited_arrive=a.unwaited_arrive or b.unwaited_arrive,
        open_dsmem_load=open_load,
        open_dsmem_load_arrived=load_arrived,
        open_dsmem_write=open_write,
        open_dsmem_write_arrived=write_arrived,
        has_any_dsmem=a.has_any_dsmem or b.has_any_dsmem,
        has_any_cluster_sync=a.has_any_cluster_sync or b.has_any_cluster_sync,
        terminated=False,
    )


def _apply_arrive(state: _SyncState, lineno: int, name: str) -> None:
    state.has_any_cluster_sync = True
    state.entry_arrived = True
    state.unwaited_arrive = (lineno, name)
    if state.open_dsmem_load is not None:
        state.open_dsmem_load_arrived = True
    if state.open_dsmem_write is not None:
        state.open_dsmem_write_arrived = True


def _apply_wait(state: _SyncState) -> None:
    state.has_any_cluster_sync = True
    if state.entry_arrived:
        state.entry_synced = True
    state.unwaited_arrive = None
    if state.open_dsmem_load is not None and state.open_dsmem_load_arrived:
        state.open_dsmem_load = None
        state.open_dsmem_load_arrived = False
    if state.open_dsmem_write is not None and state.open_dsmem_write_arrived:
        state.open_dsmem_write = None
        state.open_dsmem_write_arrived = False


def _apply_call(
    call: ast.Call,
    state: _SyncState,
    *,
    filename: str,
    symbol: str,
    methods: dict[str, ast.FunctionDef],
    call_stack: set[str],
    const_env: dict[str, bool],
    violations: list[tuple[str, str, str]],
) -> None:
    if _is_cluster_sync_call(call):
        _apply_arrive(state, call.lineno, _call_attr_name(call) or "cluster_sync")
        _apply_wait(state)
        return
    if _is_cluster_arrive_call(call):
        _apply_arrive(state, call.lineno, _call_attr_name(call) or "cluster_arrive")
        return
    if _is_cluster_wait_call(call):
        _apply_wait(state)
        return

    dsmem = _classify_dsmem_call(call)
    if dsmem is not None:
        kind, desc = dsmem
        state.has_any_dsmem = True
        if not state.entry_synced:
            violations.append(
                (
                    filename,
                    symbol,
                    f"{filename}:{call.lineno}: {symbol} performs DSMEM {kind} "
                    f"({desc}) before an entry cluster_arrive/cluster_wait barrier",
                )
            )
        if kind == "load":
            state.open_dsmem_load = (call.lineno, desc)
            state.open_dsmem_load_arrived = False
        else:
            state.open_dsmem_write = (call.lineno, desc)
            state.open_dsmem_write_arrived = False
        return

    if (
        isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "self"
    ):
        helper = methods.get(call.func.attr)
        if helper is not None and helper.name not in call_stack:
            helper_state = _walk_stmts(
                helper.body,
                state.clone(),
                filename=filename,
                symbol=symbol,
                methods=methods,
                call_stack=call_stack | {helper.name},
                is_kernel_root=False,
                has_following_cluster_activity=False,
                const_env=const_env,
                violations=violations,
            )
            # A helper's `return` exits only the helper, not the enclosing kernel.
            helper_state.terminated = False
            state.entry_arrived = helper_state.entry_arrived
            state.entry_synced = helper_state.entry_synced
            state.unwaited_arrive = helper_state.unwaited_arrive
            state.open_dsmem_load = helper_state.open_dsmem_load
            state.open_dsmem_load_arrived = helper_state.open_dsmem_load_arrived
            state.open_dsmem_write = helper_state.open_dsmem_write
            state.open_dsmem_write_arrived = helper_state.open_dsmem_write_arrived
            state.has_any_dsmem = helper_state.has_any_dsmem
            state.has_any_cluster_sync = helper_state.has_any_cluster_sync


def _calls_in_expr_order(expr: ast.AST) -> list[ast.Call]:
    """Collect Call nodes within a single expression in evaluation order."""
    calls: list[ast.Call] = []

    def _visit(node: ast.AST) -> None:
        if isinstance(node, (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef)):
            return
        if isinstance(node, ast.Call):
            for arg in node.args:
                _visit(arg)
            for kw in node.keywords:
                _visit(kw.value)
            _visit(node.func)
            calls.append(node)
            return
        for child in ast.iter_child_nodes(node):
            _visit(child)

    _visit(expr)
    return calls


def _walk_stmts(
    stmts: list[ast.stmt],
    state: _SyncState,
    *,
    filename: str,
    symbol: str,
    methods: dict[str, ast.FunctionDef],
    call_stack: set[str],
    is_kernel_root: bool,
    has_following_cluster_activity: bool,
    const_env: dict[str, bool],
    violations: list[tuple[str, str, str]],
) -> _SyncState:
    for idx, stmt in enumerate(stmts):
        if state.terminated:
            break
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue

        following_activity = (
            has_following_cluster_activity
            or _stmts_contain_cluster_activity(stmts[idx + 1 :], methods, call_stack)
        )

        if isinstance(stmt, ast.Return):
            if stmt.value is not None:
                for call in _calls_in_expr_order(stmt.value):
                    _apply_call(
                        call,
                        state,
                        filename=filename,
                        symbol=symbol,
                        methods=methods,
                        call_stack=call_stack,
                        const_env=const_env,
                        violations=violations,
                    )
            if is_kernel_root:
                if state.open_dsmem_load is not None:
                    ln, desc = state.open_dsmem_load
                    violations.append(
                        (
                            filename,
                            symbol,
                            f"{filename}:{stmt.lineno}: {symbol} executes early return "
                            f"after DSMEM load ({desc} at line {ln}) without a trailing "
                            "cluster_arrive/cluster_wait",
                        )
                    )
                if state.open_dsmem_write is not None:
                    ln, desc = state.open_dsmem_write
                    violations.append(
                        (
                            filename,
                            symbol,
                            f"{filename}:{stmt.lineno}: {symbol} executes early return "
                            f"after DSMEM write ({desc} at line {ln}) without a trailing "
                            "cluster_arrive/cluster_wait",
                        )
                    )
                if state.unwaited_arrive is not None:
                    ln, desc = state.unwaited_arrive
                    violations.append(
                        (
                            filename,
                            symbol,
                            f"{filename}:{stmt.lineno}: {symbol} executes early return "
                            f"with unwaited {desc} from line {ln}",
                        )
                    )
                if following_activity:
                    violations.append(
                        (
                            filename,
                            symbol,
                            f"{filename}:{stmt.lineno}: {symbol} executes divergent "
                            "early return before a subsequent cluster barrier or DSMEM op",
                        )
                    )
            state.terminated = True
            break

        if isinstance(stmt, ast.If):
            for call in _calls_in_expr_order(stmt.test):
                _apply_call(
                    call,
                    state,
                    filename=filename,
                    symbol=symbol,
                    methods=methods,
                    call_stack=call_stack,
                    const_env=const_env,
                    violations=violations,
                )
            guard = _classify_cluster_mode_guard(stmt.test)
            if guard is None:
                bool_guard = _extract_const_expr_bool_guard(stmt.test)
                if bool_guard is not None and bool_guard[0] in const_env:
                    guard = (
                        "positive"
                        if const_env[bool_guard[0]] == bool_guard[1]
                        else "negative"
                    )
            if guard == "positive":
                state = _walk_stmts(
                    stmt.body,
                    state,
                    filename=filename,
                    symbol=symbol,
                    methods=methods,
                    call_stack=call_stack,
                    is_kernel_root=is_kernel_root,
                    has_following_cluster_activity=following_activity,
                    const_env=const_env,
                    violations=violations,
                )
            elif guard == "negative":
                state = _walk_stmts(
                    stmt.orelse,
                    state,
                    filename=filename,
                    symbol=symbol,
                    methods=methods,
                    call_stack=call_stack,
                    is_kernel_root=is_kernel_root,
                    has_following_cluster_activity=following_activity,
                    const_env=const_env,
                    violations=violations,
                )
            else:
                then_state = _walk_stmts(
                    stmt.body,
                    state.clone(),
                    filename=filename,
                    symbol=symbol,
                    methods=methods,
                    call_stack=call_stack,
                    is_kernel_root=is_kernel_root,
                    has_following_cluster_activity=following_activity,
                    const_env=const_env,
                    violations=violations,
                )
                else_state = (
                    _walk_stmts(
                        stmt.orelse,
                        state.clone(),
                        filename=filename,
                        symbol=symbol,
                        methods=methods,
                        call_stack=call_stack,
                        is_kernel_root=is_kernel_root,
                        has_following_cluster_activity=following_activity,
                        const_env=const_env,
                        violations=violations,
                    )
                    if stmt.orelse
                    else state.clone()
                )
                state = _merge_states(then_state, else_state)
            continue

        if isinstance(stmt, (ast.For, ast.While)):
            loop_var = (
                stmt.target.id
                if isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name)
                else None
            )
            body_stmts = list(stmt.body)
            pipelined = False
            if loop_var is not None:
                has_pipe_wait = any(
                    _is_pipelined_loop_wait_guard(s, loop_var) for s in body_stmts
                )
                has_pipe_arrive = any(
                    _is_pipelined_loop_arrive_guard(s, loop_var) for s in body_stmts
                )
                if has_pipe_wait and has_pipe_arrive:
                    pipelined = True
                    body_stmts = [
                        s
                        for s in body_stmts
                        if not _is_pipelined_loop_wait_guard(s, loop_var)
                        and not _is_pipelined_loop_arrive_guard(s, loop_var)
                    ]
            body_state = _walk_stmts(
                body_stmts,
                state.clone(),
                filename=filename,
                symbol=symbol,
                methods=methods,
                call_stack=call_stack,
                is_kernel_root=is_kernel_root,
                has_following_cluster_activity=following_activity,
                const_env=const_env,
                violations=violations,
            )
            if pipelined:
                state = body_state
            else:
                state = _merge_states(state, body_state)
            continue

        if isinstance(stmt, ast.With):
            for item in stmt.items:
                for call in _calls_in_expr_order(item.context_expr):
                    _apply_call(
                        call,
                        state,
                        filename=filename,
                        symbol=symbol,
                        methods=methods,
                        call_stack=call_stack,
                        const_env=const_env,
                        violations=violations,
                    )
            state = _walk_stmts(
                stmt.body,
                state,
                filename=filename,
                symbol=symbol,
                methods=methods,
                call_stack=call_stack,
                is_kernel_root=is_kernel_root,
                has_following_cluster_activity=following_activity,
                const_env=const_env,
                violations=violations,
            )
            continue

        for call in _calls_in_expr_order(stmt):
            _apply_call(
                call,
                state,
                filename=filename,
                symbol=symbol,
                methods=methods,
                call_stack=call_stack,
                const_env=const_env,
                violations=violations,
            )

    return state


def scan_source_for_cluster_dsmem_sync_violations(
    source: str,
    filename: str = "<string>",
    *,
    _tree: ast.AST | None = None,
) -> tuple[int, int, list[tuple[str, str, str]]]:
    """Scan Python source for CTA-cluster DSMEM synchronization violations.

    Returns ``(checked_clustered_kernels, checked_dsmem_kernels, violations)``
    where each violation is ``(filename, symbol_name, message)``.
    """
    tree = ast.parse(source, filename=filename) if _tree is None else _tree
    checked_clustered = 0
    checked_dsmem = 0
    violations: list[tuple[str, str, str]] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        methods = {
            item.name: item for item in node.body if isinstance(item, ast.FunctionDef)
        }
        seen_kernels: set[str] = set()
        for item in methods.values():
            for sub in ast.walk(item):
                if not (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "launch"
                ):
                    continue
                cluster_kw = next(
                    (kw for kw in sub.keywords if kw.arg == "cluster"), None
                )
                if cluster_kw is None or _is_unit_cluster_expr(cluster_kw.value):
                    continue
                kname = _resolve_launched_kernel_name(sub, item)
                if kname is None or kname in seen_kernels:
                    continue
                knode = methods.get(kname)
                if knode is None:
                    continue
                seen_kernels.add(kname)
                checked_clustered += 1
                symbol = f"{node.name}.{kname}"
                const_flags = _collect_cluster_const_flags(knode.body, methods)
                envs = (
                    [
                        dict(zip(const_flags, vals, strict=True))
                        for vals in itertools.product(
                            (False, True), repeat=len(const_flags)
                        )
                    ]
                    if const_flags
                    else [{}]
                )
                any_dsmem = False
                kernel_violations: list[tuple[str, str, str]] = []
                for env in envs:
                    final_state = _walk_stmts(
                        knode.body,
                        _SyncState(),
                        filename=filename,
                        symbol=symbol,
                        methods=methods,
                        call_stack={kname},
                        is_kernel_root=True,
                        has_following_cluster_activity=False,
                        const_env=env,
                        violations=kernel_violations,
                    )
                    if final_state.has_any_dsmem:
                        any_dsmem = True
                    if not final_state.terminated:
                        if final_state.open_dsmem_load is not None:
                            ln, desc = final_state.open_dsmem_load
                            kernel_violations.append(
                                (
                                    filename,
                                    symbol,
                                    f"{filename}:{ln}: {symbol} performs DSMEM load ({desc}) "
                                    "without a trailing cluster_arrive/cluster_wait before CTA exit",
                                )
                            )
                        if final_state.open_dsmem_write is not None:
                            ln, desc = final_state.open_dsmem_write
                            kernel_violations.append(
                                (
                                    filename,
                                    symbol,
                                    f"{filename}:{ln}: {symbol} performs DSMEM write ({desc}) "
                                    "without a trailing cluster_arrive/cluster_wait before CTA exit",
                                )
                            )
                        if final_state.unwaited_arrive is not None:
                            ln, desc = final_state.unwaited_arrive
                            kernel_violations.append(
                                (
                                    filename,
                                    symbol,
                                    f"{filename}:{ln}: {symbol} leaves {desc} unwaited "
                                    "at CTA exit",
                                )
                            )
                if any_dsmem:
                    checked_dsmem += 1
                for item_v in dict.fromkeys(kernel_violations):
                    violations.append(item_v)

    return checked_clustered, checked_dsmem, violations


def test_all_b12x_cluster_inline_asm_has_side_effects_and_memory_clobber() -> None:
    total_checked = 0
    violations: list[str] = []
    for path in sorted(EXP.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = str(path.relative_to(REPO))
        checked, errs = scan_source_for_cluster_inline_asm_violations(
            path.read_text(encoding="utf-8"), filename=rel
        )
        total_checked += checked
        violations.extend(errs)

    assert total_checked >= 9, (
        f"Expected >=9 cluster/DSMEM inline_asm sites in b12x, found {total_checked}"
    )
    assert not violations, (
        "Cluster/DSMEM inline_asm contract violation(s) in b12x:\n  "
        + "\n  ".join(violations)
    )


def test_all_b12x_clustered_kernels_enforce_dsmem_sync_invariants() -> None:
    total_clustered = 0
    total_dsmem = 0
    violations: list[str] = []
    for path in sorted(EXP.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = str(path.relative_to(REPO))
        clustered, dsmem, errs = scan_source_for_cluster_dsmem_sync_violations(
            path.read_text(encoding="utf-8"), filename=rel
        )
        total_clustered += clustered
        total_dsmem += dsmem
        violations.extend(msg for _fname, _symbol, msg in errs)

    assert total_clustered >= 12, (
        f"Expected >=12 clustered kernels in b12x, found {total_clustered}"
    )
    assert total_dsmem >= 10, (
        f"Expected >=10 clustered DSMEM kernels in b12x, found {total_dsmem}"
    )
    assert not violations, (
        "Cluster DSMEM synchronization violation(s) in b12x:\n  "
        + "\n  ".join(violations)
    )


def test_cluster_dsmem_sync_scanner_catches_regressions_and_allows_valid_patterns() -> (
    None
):
    bad_inline_asm = [
        # mapa.shared::cluster with has_side_effects=False.
        (
            "def bad_mapa(a, r):\n"
            "    return llvm.inline_asm(\n"
            "        T.i32(), [a, r], 'mapa.shared::cluster.u32 $0, $1, $2;', '=r,r,r',\n"
            "        has_side_effects=False,\n"
            "    )\n",
            "has_side_effects=True",
        ),
        # ld.shared::cluster missing ~{memory}.
        (
            "def bad_ld_dsm(a, r):\n"
            "    return llvm.inline_asm(\n"
            "        T.f32(), [a, r],\n"
            "        'mapa.shared::cluster.u32 r, $1, $2; ld.shared::cluster.f32 $0, [r];',\n"
            "        '=f,r,r', has_side_effects=True,\n"
            "    )\n",
            "~{memory}",
        ),
        # st.shared::cluster missing ~{memory}.
        (
            "def bad_st_dsm(a, v):\n"
            "    llvm.inline_asm(\n"
            "        None, [a, v], 'st.shared::cluster.f32 [$0], $1;', 'r,f',\n"
            "        has_side_effects=True,\n"
            "    )\n",
            "~{memory}",
        ),
        # barrier.cluster with has_side_effects=False.
        (
            "def bad_bar():\n"
            "    llvm.inline_asm(\n"
            "        None, [], 'barrier.cluster.arrive.aligned;', '',\n"
            "        has_side_effects=False,\n"
            "    )\n",
            "has_side_effects=True",
        ),
    ]
    for src, expected in bad_inline_asm:
        checked, errs = scan_source_for_cluster_inline_asm_violations(src)
        assert checked == 1 and errs, f"Expected violation ({expected!r}) for:\n{src}"
        assert any(expected in msg for msg in errs), f"Expected {expected!r} in {errs}"

    good_inline_asm = [
        (
            "def good_mapa(a, r):\n"
            "    return llvm.inline_asm(\n"
            "        T.i32(), [a, r], 'mapa.shared::cluster.u32 $0, $1, $2;', '=r,r,r',\n"
            "        has_side_effects=True,\n"
            "    )\n"
        ),
        (
            "def good_ld_dsm(a, r):\n"
            "    return llvm.inline_asm(\n"
            "        T.f32(), [a, r],\n"
            "        'mapa.shared::cluster.u32 r, $1, $2; ld.shared::cluster.f32 $0, [r];',\n"
            "        '=f,r,r,~{memory}', has_side_effects=True,\n"
            "    )\n"
        ),
    ]
    for src in good_inline_asm:
        checked, errs = scan_source_for_cluster_inline_asm_violations(src)
        assert checked == 1 and not errs, f"Unexpected violation(s) {errs} for:\n{src}"

    bad_kernels = [
        # Missing entry cluster barrier before _st_cluster.
        (
            "class BadMissingEntryBarrier:\n"
            "    def __call__(self, x, stream):\n"
            "        self.kernel(x).launch(grid=(4, 1, 1), block=(256, 1, 1), cluster=(4, 1, 1), stream=stream)\n"
            "    @cute.kernel\n"
            "    def kernel(self, x):\n"
            "        _st_cluster(x, Int32(0), Float32(0.0))\n"
            "        cute.arch.cluster_arrive()\n"
            "        cute.arch.cluster_wait()\n",
            "before an entry cluster_arrive/cluster_wait barrier",
        ),
        # Entry arrive without entry wait before DSMEM access.
        (
            "class BadArriveWithoutWait:\n"
            "    def __call__(self, x, stream):\n"
            "        self.kernel(x).launch(grid=(4, 1, 1), block=(256, 1, 1), cluster=(4, 1, 1), stream=stream)\n"
            "    @cute.kernel\n"
            "    def kernel(self, x):\n"
            "        cute.arch.cluster_arrive_relaxed()\n"
            "        _st_cluster(x, Int32(0), Float32(0.0))\n"
            "        cute.arch.cluster_arrive()\n"
            "        cute.arch.cluster_wait()\n",
            "before an entry cluster_arrive/cluster_wait barrier",
        ),
        # Missing trailing cluster barrier after ld_dsm_v4_f32.
        (
            "class BadMissingTrailingBarrierLoad:\n"
            "    def __call__(self, x, stream):\n"
            "        self.kernel(x).launch(grid=(1, 4, 1), block=(128, 1, 1), cluster=(1, 4, 1), stream=stream)\n"
            "    @cute.kernel\n"
            "    def kernel(self, x):\n"
            "        cute.arch.cluster_arrive()\n"
            "        cute.arch.cluster_wait()\n"
            "        if k_split == Int32(0):\n"
            "            v = ld_dsm_v4_f32(x, Int32(0))\n",
            "without a trailing cluster_arrive/cluster_wait before CTA exit",
        ),
        # Missing trailing cluster_wait after trailing cluster_arrive.
        (
            "class BadUnwaitedTrailingArrive:\n"
            "    def __call__(self, x, stream):\n"
            "        self.kernel(x).launch(grid=(4, 1, 1), block=(128, 1, 1), cluster=(4, 1, 1), stream=stream)\n"
            "    @cute.kernel\n"
            "    def kernel(self, x):\n"
            "        cute.arch.cluster_arrive()\n"
            "        cute.arch.cluster_wait()\n"
            "        v = _ld_dsm_f32(x, Int32(0))\n"
            "        cute.arch.cluster_arrive()\n",
            "without a trailing cluster_arrive/cluster_wait before CTA exit",
        ),
        # Divergent early return before cluster barrier.
        (
            "class BadEarlyReturnBeforeBarrier:\n"
            "    def __call__(self, x, stream):\n"
            "        self.kernel(x).launch(grid=(1, 4, 1), block=(128, 1, 1), cluster=(1, 4, 1), stream=stream)\n"
            "    @cute.kernel\n"
            "    def kernel(self, x):\n"
            "        if k_split > Int32(0):\n"
            "            return\n"
            "        cute.arch.cluster_arrive()\n"
            "        cute.arch.cluster_wait()\n"
            "        v = ld_dsm_v4_f32(x, Int32(0))\n"
            "        cute.arch.cluster_arrive()\n"
            "        cute.arch.cluster_wait()\n",
            "divergent early return",
        ),
        # Early return between DSMEM load and trailing barrier.
        (
            "class BadEarlyReturnBetweenBarriers:\n"
            "    def __call__(self, x, stream):\n"
            "        self.kernel(x).launch(grid=(1, 4, 1), block=(128, 1, 1), cluster=(1, 4, 1), stream=stream)\n"
            "    @cute.kernel\n"
            "    def kernel(self, x):\n"
            "        cute.arch.cluster_arrive()\n"
            "        cute.arch.cluster_wait()\n"
            "        v = ld_dsm_v4_f32(x, Int32(0))\n"
            "        if tid == Int32(0):\n"
            "            return\n"
            "        cute.arch.cluster_arrive()\n"
            "        cute.arch.cluster_wait()\n",
            "early return after DSMEM load",
        ),
        # One-sided const_expr trailing arrive omits arrive when flag is False.
        (
            "class BadOneSidedConstExprArrive:\n"
            "    def __call__(self, x, stream):\n"
            "        self.kernel(x).launch(grid=(self.cluster_size, 1, 1), block=(128, 1, 1), cluster=(self.cluster_size, 1, 1), stream=stream)\n"
            "    @cute.kernel\n"
            "    def kernel(self, x):\n"
            "        if const_expr(self.cluster_size > 1):\n"
            "            cute.arch.cluster_arrive()\n"
            "            cute.arch.cluster_wait()\n"
            "            v = _ld_dsm_f32(x, Int32(0))\n"
            "            if const_expr(self.early_pdl):\n"
            "                cute.arch.cluster_arrive()\n"
            "        if const_expr(self.cluster_size > 1):\n"
            "            cute.arch.cluster_wait()\n",
            "without a trailing cluster_arrive/cluster_wait before CTA exit",
        ),
    ]
    for src, expected in bad_kernels:
        _, _, errs = scan_source_for_cluster_dsmem_sync_violations(src)
        assert errs, f"Expected violation ({expected!r}) for:\n{src}"
        assert any(expected in msg for _, _, msg in errs), (
            f"Expected {expected!r} in {errs}"
        )

    good_kernels = [
        # Split-phase entry barrier + _st_cluster + trailing barrier.
        (
            "class GoodSplitPhaseStore:\n"
            "    def __call__(self, x, stream):\n"
            "        self.kernel(x).launch(grid=(4, 1, 1), block=(256, 1, 1), cluster=(4, 1, 1), stream=stream)\n"
            "    @cute.kernel\n"
            "    def kernel(self, x):\n"
            "        if request < seqs:\n"
            "            if cutlass.const_expr(self.tiles > 1):\n"
            "                cute.arch.cluster_arrive_relaxed()\n"
            "            if cutlass.const_expr(self.tiles > 1):\n"
            "                cute.arch.cluster_wait()\n"
            "            if cutlass.const_expr(self.tiles > 1):\n"
            "                _st_cluster(x, Int32(0), Float32(0.0))\n"
            "            if cutlass.const_expr(self.tiles > 1):\n"
            "                cute.arch.cluster_arrive()\n"
            "                cute.arch.cluster_wait()\n"
        ),
        # Split-phase trailing barrier after _ld_dsm_f32 (mirrors ClusterMhcPostYNorm).
        (
            "class GoodSplitPhaseLoad:\n"
            "    def __call__(self, x, stream):\n"
            "        self.kernel(x).launch(grid=(self.cluster_size, 1, 1), block=(128, 1, 1), cluster=(self.cluster_size, 1, 1), stream=stream)\n"
            "    @cute.kernel\n"
            "    def kernel(self, x):\n"
            "        if const_expr(self.cluster_size > 1):\n"
            "            cute.arch.cluster_arrive()\n"
            "            cute.arch.cluster_wait()\n"
            "            v = _ld_dsm_f32(x, Int32(0))\n"
            "            cute.arch.cluster_arrive()\n"
            "        y = v + Float32(1.0)\n"
            "        if const_expr(self.cluster_size > 1):\n"
            "            cute.arch.cluster_wait()\n"
        ),
        # Transitive helper DSMEM load with trailing barrier in caller (mirrors ClusterMhcAllReducePostYNorm).
        (
            "class GoodHelperDsmem:\n"
            "    def __call__(self, x, stream):\n"
            "        self.kernel(x).launch(grid=(self.cluster_size, 1, 1), block=(128, 1, 1), cluster=(self.cluster_size, 1, 1), stream=stream)\n"
            "    @cute.kernel\n"
            "    def kernel(self, x):\n"
            "        self._run_row(x)\n"
            "        if const_expr(self.cluster_size > 1):\n"
            "            cute.arch.cluster_arrive()\n"
            "            cute.arch.cluster_wait()\n"
            "    @cute.jit\n"
            "    def _run_row(self, x):\n"
            "        if const_expr(self.cluster_size > 1):\n"
            "            cute.arch.cluster_arrive()\n"
            "            cute.arch.cluster_wait()\n"
            "            v = _ld_dsm_f32(x, Int32(0))\n"
        ),
        # Split-phase trailing barrier after _ld_dsm_f32 with complementary const_expr guards.
        (
            "class GoodSplitPhaseLoadComplementaryConstExpr:\n"
            "    def __call__(self, x, stream):\n"
            "        self.kernel(x).launch(grid=(self.cluster_size, 1, 1), block=(128, 1, 1), cluster=(self.cluster_size, 1, 1), stream=stream)\n"
            "    @cute.kernel\n"
            "    def kernel(self, x):\n"
            "        if const_expr(self.cluster_size > 1):\n"
            "            cute.arch.cluster_arrive()\n"
            "            cute.arch.cluster_wait()\n"
            "            v = _ld_dsm_f32(x, Int32(0))\n"
            "            if const_expr(self.early_pdl):\n"
            "                cute.arch.cluster_arrive()\n"
            "        y = v + Float32(1.0)\n"
            "        if const_expr(self.cluster_size > 1):\n"
            "            if const_expr(not self.early_pdl):\n"
            "                cute.arch.cluster_arrive()\n"
            "            cute.arch.cluster_wait()\n"
        ),
        # Barrier-only PCIe cluster without DSMEM accesses.
        (
            "class GoodBarrierOnlyCluster:\n"
            "    def __call__(self, x, stream):\n"
            "        self.kernel(x).launch(grid=(8, 1, 1), block=(128, 1, 1), cluster=(8, 1, 1), stream=stream)\n"
            "    @cute.kernel\n"
            "    def kernel(self, x):\n"
            "        cute.arch.cluster_arrive()\n"
            "        cute.arch.cluster_wait()\n"
        ),
    ]
    for src in good_kernels:
        _, _, errs = scan_source_for_cluster_dsmem_sync_violations(src)
        assert not errs, f"Unexpected violation(s) {errs} for:\n{src}"
