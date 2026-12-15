"""Static AST lint: guard UnifiedPrefillMGKernel IO empty-mbarrier waits to active producer warps.

In ``UnifiedPrefillMGKernel`` (``prefill_mg.py``), empty mbarriers
(``swa_empty_bar``, ``idx_empty_bar``, and GLM-Next's ``mbar_base + n_buf``)
are released by math warps as each tile is consumed, while only the active
producer IO warps arrive on the paired full mbarriers:

  - ``use_swa32_pipe`` SWA32 gather (``io_issue_gather_dsv41_swa32``) runs only
    on a single IO warp (``io_lane < Int32(32)``, ``swa_full_arrive_count = 1``).
  - DSV4.1 64-row SWA/Indexed gathers run on ``io_lane < Int32(dsv41_active_lanes)``
    (``min(bi, io_threads)`` = 64 lanes, 2 warps).
  - GLM-Next FP8 gathers run on ``io_lane < Int32(glm_active_lanes)``
    (``min(bi, _PREFILL_IO_THREADS)`` = 64 lanes, 2 warps).

If an idle IO warp (e.g. ``io_lane >= 32`` in ``use_swa32_pipe``, or
``io_lane >= 64`` when ``blk320=False`` / GLM-Next) executes
``cute.arch.mbarrier_wait`` on an empty mbarrier without participating in the
paired full-mbarrier arrival, math warps can consume 4+ tiles, wrap the
1-bit empty-mbarrier parity (``0 -> 1 -> 0``), and exit before the delayed
idle warp polls ``phase=0`` — leaving that warp permanently wedged in
``SYNCS.PHASECHK`` while the rest of the CTA has exited.

Conversely, narrowing a 2-warp (64-lane) pipeline wait to ``io_lane < Int32(32)``
would either skip Warp 9's gather/arrival (deadlocking math on
``mbar_arrive_count == 2``) or let Warp 9 bypass the empty wait and overwrite
live SMEM.

Similarly, in the ``use_swa32_pipe`` + ``has_extra`` handoff
(``num_extra_tiles > 1``), an Indexed IO warp that did not execute the SWA32
loop cannot poll ``swa_empty_bar`` directly (it could observe ``phase=0``
early on a ``phase=1`` wait and overwrite live SWA32 SMEM, or miss a wrap).
Only ``io_lane < Int32(32)`` may wait on ``swa_empty_bar``, followed outside
any ``io_lane`` guard by ``cute.arch.barrier(barrier_id=1, number_of_threads=dsv41_active_lanes)``
synchronizing active Indexed IO warps before refilling Indexed slots ``0..1``.
"""

from __future__ import annotations

import ast
from pathlib import Path

from ._ast_helpers import call_attr_name as _call_attr_name, const_int as _const_int

REPO = Path(__file__).resolve().parents[4]
PREFILL_MG_REL = Path(
    "flashinfer/experimental/b12x/attention/_shared/mla/prefill_mg.py"
)


def _is_io_branch_test(test: ast.AST) -> bool:
    return isinstance(test, ast.Name) and test.id == "is_io"


def _unwrap_const_expr(test: ast.AST) -> ast.AST:
    if (
        isinstance(test, ast.Call)
        and _call_attr_name(test) == "const_expr"
        and len(test.args) == 1
        and not test.keywords
    ):
        return test.args[0]
    return test


def _is_const_expr_name(test: ast.AST, name: str) -> bool:
    inner = _unwrap_const_expr(test)
    return isinstance(inner, ast.Name) and inner.id == name


def _has_positive_const_expr_flag(test: ast.AST, name: str) -> bool:
    inner = _unwrap_const_expr(test)
    if isinstance(inner, ast.Name) and inner.id == name:
        return True
    if isinstance(inner, ast.BoolOp) and isinstance(inner.op, ast.And):
        return any(isinstance(v, ast.Name) and v.id == name for v in inner.values)
    return False


def _unwrap_int32(node: ast.AST) -> ast.AST:
    if (
        isinstance(node, ast.Call)
        and _call_attr_name(node) == "Int32"
        and len(node.args) == 1
        and not node.keywords
    ):
        return node.args[0]
    return node


def _extract_int_bound(node: ast.AST) -> int | None:
    """Return literal int bound for ``32`` or ``Int32(32)``, else None."""
    return _const_int(_unwrap_int32(node))


def _extract_name_bound(node: ast.AST) -> str | None:
    """Return bare identifier for ``foo`` or ``Int32(foo)``, else None."""
    inner = _unwrap_int32(node)
    if isinstance(inner, ast.Name):
        return inner.id
    return None


def _io_lane_lt_bounds(test: ast.AST) -> list[tuple[str, int | None, str | None]]:
    """Extract all ``io_lane < <rhs>`` conjuncts from an ``if`` condition.

    Returns a list of ``(unparsed_rhs, literal_int_or_None, ident_name_or_None)``
    tuples for conjunctive (``and``) terms of the form ``io_lane < rhs``.
    """
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        out: list[tuple[str, int | None, str | None]] = []
        for v in test.values:
            out.extend(_io_lane_lt_bounds(v))
        return out
    if (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Lt)
        and isinstance(test.left, ast.Name)
        and test.left.id == "io_lane"
    ):
        rhs = test.comparators[0]
        return [(ast.unparse(rhs), _extract_int_bound(rhs), _extract_name_bound(rhs))]
    return []


def _test_references_lane_filter(test: ast.AST) -> bool:
    """Return True if an ``if`` test references ``io_lane`` or ``io_active``."""
    return any(
        isinstance(n, ast.Name) and n.id in {"io_lane", "io_active"}
        for n in ast.walk(test)
    )


def _is_dsv41_active_barrier_id_1_call(node: ast.AST) -> bool:
    """Return True iff ``node`` is ``barrier(barrier_id=1, number_of_threads=dsv41_active_lanes)``."""
    if not isinstance(node, ast.Call) or _call_attr_name(node) != "barrier":
        return False
    has_bar_1 = False
    num_threads_node: ast.AST | None = None
    for kw in node.keywords:
        if kw.arg == "barrier_id" and _const_int(kw.value) == 1:
            has_bar_1 = True
        elif kw.arg == "number_of_threads":
            num_threads_node = kw.value
    if not has_bar_1 and node.args and _const_int(node.args[0]) == 1:
        has_bar_1 = True
    if not has_bar_1 or num_threads_node is None:
        return False
    return _extract_name_bound(num_threads_node) == "dsv41_active_lanes"


def _stmt_has_unguarded_dsv41_barrier_id_1(stmt: ast.stmt) -> bool:
    """Return True if ``stmt`` executes an active-IO ``barrier(barrier_id=1, ...)``
    without being nested inside an ``io_lane`` or ``io_active`` sub-guard."""
    if isinstance(stmt, ast.If):
        if _test_references_lane_filter(stmt.test):
            return False
        return any(_stmt_has_unguarded_dsv41_barrier_id_1(s) for s in stmt.body) or any(
            _stmt_has_unguarded_dsv41_barrier_id_1(s) for s in stmt.orelse
        )
    if isinstance(stmt, ast.With):
        return any(_stmt_has_unguarded_dsv41_barrier_id_1(s) for s in stmt.body)
    if isinstance(stmt, (ast.For, ast.While)):
        return False
    return any(_is_dsv41_active_barrier_id_1_call(sub) for sub in ast.walk(stmt))


def _is_num_extra_gt_1(test: ast.AST) -> bool:
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return any(_is_num_extra_gt_1(v) for v in test.values)
    if (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Gt)
        and isinstance(test.left, ast.Name)
        and test.left.id == "num_extra_tiles"
    ):
        return _extract_int_bound(test.comparators[0]) == 1
    return False


def scan_prefill_mg_io_mbarrier_guards(
    source: str, filename: str = "<string>"
) -> tuple[list[str], int]:
    """Scan ``UnifiedPrefillMGKernel._body`` IO branch for unguarded ``mbarrier_wait`` calls.

    Returns ``(violations, wait_count)``.
    """
    tree = ast.parse(source, filename=filename)
    violations: list[str] = []

    target_cls: ast.ClassDef | None = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "UnifiedPrefillMGKernel":
            target_cls = node
            break
    if target_cls is None:
        return [f"{filename}: missing class UnifiedPrefillMGKernel"], 0

    body_fn: ast.FunctionDef | None = None
    for node in target_cls.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_body":
            body_fn = node
            break
    if body_fn is None:
        return [f"{filename}: missing UnifiedPrefillMGKernel._body"], 0

    io_if: ast.If | None = None
    for stmt in body_fn.body:
        if isinstance(stmt, ast.If) and _is_io_branch_test(stmt.test):
            io_if = stmt
            break
    if io_if is None:
        return [f"{filename}: missing `if is_io:` branch in _body"], 0

    wait_count = 0
    saw_swa32_has_extra_handoff = False

    def _walk_stmts(
        stmts: list[ast.stmt],
        *,
        lane_guards: tuple[tuple[str, int | None, str | None], ...],
        in_glm_next_fp8: bool,
        in_dsv41: bool,
        in_swa32: bool,
        in_has_extra: bool,
    ) -> None:
        nonlocal wait_count, saw_swa32_has_extra_handoff
        for stmt in stmts:
            if isinstance(stmt, ast.If):
                extra_guards = tuple(_io_lane_lt_bounds(stmt.test))
                child_guards = lane_guards + extra_guards
                child_glm = in_glm_next_fp8 or _is_const_expr_name(
                    stmt.test, "is_glm_next_fp8"
                )
                child_dsv41 = in_dsv41 or _has_positive_const_expr_flag(
                    stmt.test, "is_dsv41"
                )
                child_swa32 = in_swa32 or _is_const_expr_name(
                    stmt.test, "use_swa32_pipe"
                )
                child_has_extra = in_has_extra or _is_const_expr_name(
                    stmt.test, "has_extra"
                )

                # Check the use_swa32_pipe + has_extra + num_extra_tiles > 1 handoff:
                # must wait on swa_empty_bar under io_lane < Int32(32) and follow
                # outside any io_lane guard with
                # barrier(barrier_id=1, number_of_threads=dsv41_active_lanes)
                # to synchronize active Indexed IO warps.
                if child_swa32 and child_has_extra and _is_num_extra_gt_1(stmt.test):
                    saw_swa32_has_extra_handoff = True
                    last_wait_stmt_idx: int | None = None
                    bar1_stmt_idx: int | None = None
                    for idx, sub_stmt in enumerate(stmt.body):
                        if any(
                            isinstance(sub, ast.Call)
                            and _call_attr_name(sub) == "mbarrier_wait"
                            for sub in ast.walk(sub_stmt)
                        ):
                            last_wait_stmt_idx = idx
                        if (
                            _stmt_has_unguarded_dsv41_barrier_id_1(sub_stmt)
                            and bar1_stmt_idx is None
                        ):
                            bar1_stmt_idx = idx
                    if last_wait_stmt_idx is not None and (
                        bar1_stmt_idx is None
                        or not (last_wait_stmt_idx < bar1_stmt_idx)
                    ):
                        violations.append(
                            f"{filename}:{stmt.lineno}: use_swa32_pipe has_extra "
                            "num_extra_tiles > 1 handoff must follow its io_lane < 32 "
                            "swa_empty_bar wait with an unguarded "
                            "cute.arch.barrier(barrier_id=1, number_of_threads=dsv41_active_lanes)"
                        )

                _walk_stmts(
                    stmt.body,
                    lane_guards=child_guards,
                    in_glm_next_fp8=child_glm,
                    in_dsv41=child_dsv41,
                    in_swa32=child_swa32,
                    in_has_extra=child_has_extra,
                )
                # Else / elif does NOT inherit the positive test's guards or flags.
                _walk_stmts(
                    stmt.orelse,
                    lane_guards=lane_guards,
                    in_glm_next_fp8=in_glm_next_fp8,
                    in_dsv41=in_dsv41,
                    in_swa32=in_swa32,
                    in_has_extra=in_has_extra,
                )
            elif isinstance(stmt, (ast.For, ast.While)):
                _walk_stmts(
                    stmt.body,
                    lane_guards=lane_guards,
                    in_glm_next_fp8=in_glm_next_fp8,
                    in_dsv41=in_dsv41,
                    in_swa32=in_swa32,
                    in_has_extra=in_has_extra,
                )
                _walk_stmts(
                    stmt.orelse,
                    lane_guards=lane_guards,
                    in_glm_next_fp8=in_glm_next_fp8,
                    in_dsv41=in_dsv41,
                    in_swa32=in_swa32,
                    in_has_extra=in_has_extra,
                )
            elif isinstance(stmt, ast.With):
                _walk_stmts(
                    stmt.body,
                    lane_guards=lane_guards,
                    in_glm_next_fp8=in_glm_next_fp8,
                    in_dsv41=in_dsv41,
                    in_swa32=in_swa32,
                    in_has_extra=in_has_extra,
                )
            else:
                for sub in ast.walk(stmt):
                    if (
                        isinstance(sub, ast.Call)
                        and _call_attr_name(sub) == "mbarrier_wait"
                    ):
                        wait_count += 1
                        if not lane_guards:
                            violations.append(
                                f"{filename}:{sub.lineno}: IO mbarrier_wait is not "
                                "nested inside an explicit `io_lane < ...` active-warp guard"
                            )
                            continue

                        guards_str = ", ".join(
                            f"io_lane < {rhs}" for rhs, _, _ in lane_guards
                        )
                        if in_swa32:
                            has_warp0_guard = any(
                                bound == 32 for _, bound, _ in lane_guards
                            )
                            all_allowed = all(
                                bound == 32 or name == "dsv41_active_lanes"
                                for _, bound, name in lane_guards
                            )
                            if not (has_warp0_guard and all_allowed):
                                violations.append(
                                    f"{filename}:{sub.lineno}: use_swa32_pipe IO "
                                    "mbarrier_wait must be guarded by `io_lane < Int32(32)` "
                                    f"(found: {guards_str})"
                                )
                        elif in_glm_next_fp8:
                            all_exact_glm = all(
                                name == "glm_active_lanes" for _, _, name in lane_guards
                            )
                            if not all_exact_glm:
                                violations.append(
                                    f"{filename}:{sub.lineno}: is_glm_next_fp8 IO "
                                    "mbarrier_wait must be guarded strictly by "
                                    "`io_lane < Int32(glm_active_lanes)` "
                                    f"(found: {guards_str})"
                                )
                        elif in_dsv41:
                            all_exact_dsv41 = all(
                                name == "dsv41_active_lanes"
                                for _, _, name in lane_guards
                            )
                            if not all_exact_dsv41:
                                violations.append(
                                    f"{filename}:{sub.lineno}: DSV4.1 64-row IO "
                                    "mbarrier_wait must be guarded strictly by "
                                    "`io_lane < Int32(dsv41_active_lanes)` "
                                    f"(found: {guards_str})"
                                )
                        else:
                            violations.append(
                                f"{filename}:{sub.lineno}: IO mbarrier_wait in "
                                "unrecognized pipeline branch (add explicit producer-warp "
                                f"allowlist entry; found: {guards_str})"
                            )

    _walk_stmts(
        io_if.body,
        lane_guards=(),
        in_glm_next_fp8=False,
        in_dsv41=False,
        in_swa32=False,
        in_has_extra=False,
    )
    if wait_count == 0:
        violations.append(f"{filename}: found 0 mbarrier_wait calls inside `if is_io:`")
    if not saw_swa32_has_extra_handoff:
        violations.append(
            f"{filename}: missing expected use_swa32_pipe + has_extra handoff block"
        )
    return violations, wait_count


def test_prefill_mg_io_mbarrier_waits_are_active_warp_guarded() -> None:
    path = REPO / PREFILL_MG_REL
    violations, wait_count = scan_prefill_mg_io_mbarrier_guards(
        path.read_text(encoding="utf-8"), filename=PREFILL_MG_REL.as_posix()
    )
    assert not violations, (
        "UnifiedPrefillMGKernel IO empty-mbarrier waits must be restricted to "
        "active producer warps to prevent phase-wrap deadlocks:\n  "
        + "\n  ".join(violations)
    )
    # Guard against accidental vacuity if prefill_mg.py is refactored:
    # GLM-Next (1) + swa32 loop (1) + swa32 handoff (2) + 64-row SWA (2) + Indexed 3-stage (1) = 7.
    assert wait_count >= 7, f"expected >= 7 IO mbarrier_wait sites, found {wait_count}"


def test_scanner_rejects_idle_io_warp_mbarrier_wait_patterns() -> None:
    valid_src = """
class UnifiedPrefillMGKernel:
    def _body(self):
        if is_io:
            if cutlass.const_expr(is_glm_next_fp8):
                if io_lane < Int32(glm_active_lanes):
                    cute.arch.mbarrier_wait(empty_bar, phase=0)
            elif cutlass.const_expr(is_dsv41 and not dsv41_fp8_pv):
                if cutlass.const_expr(use_swa32_pipe):
                    if swa_sub_tiles > Int32(0):
                        if io_lane < Int32(32):
                            cute.arch.mbarrier_wait(swa_empty_bar, phase=0)
                        if cutlass.const_expr(has_extra):
                            if io_lane < Int32(dsv41_active_lanes) and num_extra_tiles > Int32(0):
                                if num_extra_tiles > Int32(1):
                                    if io_lane < Int32(32):
                                        cute.arch.mbarrier_wait(swa_empty_bar, phase=0)
                                    if cutlass.const_expr(dsv41_active_lanes > 32):
                                        cute.arch.barrier(barrier_id=1, number_of_threads=dsv41_active_lanes)
                elif io_active and active_main_tiles > Int32(0):
                    if io_lane < Int32(dsv41_active_lanes) and active_main_tiles > Int32(2):
                        cute.arch.mbarrier_wait(swa_empty_bar, phase=0)
                if cutlass.const_expr(has_extra):
                    if io_lane < Int32(dsv41_active_lanes) and num_extra_tiles > Int32(0):
                        cute.arch.mbarrier_wait(idx_empty_bar, phase=0)
"""
    violations, count = scan_prefill_mg_io_mbarrier_guards(valid_src)
    assert not violations, violations
    assert count == 5

    # 1. Exact SM121 GB10 bug: io_active-only guard on use_swa32_pipe.
    bad_io_active = valid_src.replace("if io_lane < Int32(32):", "if io_active:")
    v1, _ = scan_prefill_mg_io_mbarrier_guards(bad_io_active)
    assert len(v1) >= 2

    # 2. Warp-9 bug under blk320=True: io_lane < Int32(64) on use_swa32_pipe.
    bad_warp9 = valid_src.replace("if io_lane < Int32(32):", "if io_lane < Int32(64):")
    v2, _ = scan_prefill_mg_io_mbarrier_guards(bad_warp9)
    assert len(v2) >= 2
    assert all("io_lane < Int32(32)" in msg for msg in v2)

    # 3. Missing barrier(barrier_id=1) in use_swa32_pipe has_extra handoff.
    bad_no_bar1 = valid_src.replace(
        "cute.arch.barrier(barrier_id=1, number_of_threads=dsv41_active_lanes)",
        "pass",
    )
    v3, _ = scan_prefill_mg_io_mbarrier_guards(bad_no_bar1)
    assert any("barrier(barrier_id=1" in msg for msg in v3)

    # 4. Unguarded GLM-Next mbarrier_wait.
    bad_glm = valid_src.replace(
        "if io_lane < Int32(glm_active_lanes):", "if loop_tiles > Int32(0):"
    )
    v4, _ = scan_prefill_mg_io_mbarrier_guards(bad_glm)
    assert any("active-warp guard" in msg for msg in v4)

    # 5. Overly wide literal IO bound (includes idle warps 10-11).
    bad_wide = valid_src.replace(
        "if io_lane < Int32(glm_active_lanes):", "if io_lane < Int32(128):"
    )
    v5, _ = scan_prefill_mg_io_mbarrier_guards(bad_wide)
    assert any("io_lane < Int32(glm_active_lanes)" in msg for msg in v5)

    # 6. Overly wide non-literal expression (e.g. self.block_threads).
    bad_block_threads = valid_src.replace(
        "if io_lane < Int32(glm_active_lanes):", "if io_lane < self.block_threads:"
    )
    v6, _ = scan_prefill_mg_io_mbarrier_guards(bad_block_threads)
    assert any("io_lane < Int32(glm_active_lanes)" in msg for msg in v6)

    # 7. Under-wide bound (io_lane < Int32(32)) on 2-warp GLM-Next and DSV4.1 64-row waits.
    bad_narrow_glm = valid_src.replace(
        "if io_lane < Int32(glm_active_lanes):", "if io_lane < Int32(32):"
    )
    v7a, _ = scan_prefill_mg_io_mbarrier_guards(bad_narrow_glm)
    assert any("io_lane < Int32(glm_active_lanes)" in msg for msg in v7a)

    bad_narrow_dsv41 = valid_src.replace(
        "if io_lane < Int32(dsv41_active_lanes) and active_main_tiles > Int32(2):",
        "if io_lane < Int32(32) and active_main_tiles > Int32(2):",
    )
    v7b, _ = scan_prefill_mg_io_mbarrier_guards(bad_narrow_dsv41)
    assert any("io_lane < Int32(dsv41_active_lanes)" in msg for msg in v7b)

    # 8. Wrong barrier_id=1 thread count (CTA-wide or self.io_threads=128 under blk320=False).
    for bad_threads in (
        "self.io_barrier_threads",
        "self.io_threads",
        "_PREFILL_IO_THREADS",
    ):
        bad_bar1_threads = valid_src.replace(
            "number_of_threads=dsv41_active_lanes",
            f"number_of_threads={bad_threads}",
        )
        v8, _ = scan_prefill_mg_io_mbarrier_guards(bad_bar1_threads)
        assert any("barrier(barrier_id=1" in msg for msg in v8), bad_threads

    # 9. barrier(barrier_id=1, ...) misplaced inside a separate io_lane < Int32(32) guard.
    bad_guarded_bar1 = valid_src.replace(
        "if cutlass.const_expr(dsv41_active_lanes > 32):",
        "if io_lane < Int32(32):",
    )
    v9, _ = scan_prefill_mg_io_mbarrier_guards(bad_guarded_bar1)
    assert any("barrier(barrier_id=1" in msg for msg in v9)
