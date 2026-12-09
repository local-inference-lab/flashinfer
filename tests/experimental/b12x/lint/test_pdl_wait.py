"""Static AST lint: enforce SM12x PDL griddepcontrol.wait ordering in b12x.

Under Programmatic Dependent Launch (PDL), a kernel launched with
``use_pdl != False`` (CuTe-DSL) or ``launch_pdl != False`` (Triton) may begin
executing concurrently with the preceding grid on the same stream as soon as the
preceding grid executes ``griddepcontrol.launch_dependents``. Because
``griddepcontrol.launch_dependents`` does not drain prior global stores, every
PDL-launched consumer kernel must execute ``griddepcontrol.wait`` before reading
dynamic producer outputs, writing aliased buffers, or releasing downstream
dependents.

This stdlib-only AST check enforces across ``flashinfer/experimental/b12x``:
  - Every CuTe-DSL ``@cute.kernel`` launched with ``use_pdl`` (other than
    literal ``False``) emits a PDL wait (``griddepcontrol_wait``, ``_pdl_wait``,
    ``pdl_wait``, or inline PTX ``griddepcontrol.wait``) in the kernel or a
    transitive helper.
  - No CuTe-DSL kernel launched with ``use_pdl != False`` emits
    ``griddepcontrol_launch_dependents`` before its PDL wait.
  - No CuTe-DSL or Triton PDL consumer kernel executes global stores before its
    PDL wait (outside an explicit allowlist of internal same-op disjoint-scratch
    pipelines).
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
EXP = REPO / "flashinfer/experimental/b12x"

WAIT_CALL_NAMES = frozenset(
    {"griddepcontrol_wait", "gdc_wait", "_pdl_wait", "pdl_wait"}
)
LAUNCH_DEP_CALL_NAMES = frozenset(
    {
        "griddepcontrol_launch_dependents",
        "gdc_launch_dependents",
        "_pdl_launch",
        "pdl_launch",
    }
)
GLOBAL_STORE_PREFIXES = ("st_global",)
GLOBAL_STORE_CALL_NAMES = frozenset({"store", "atomic_add", "atomic_cas"})

# Internal same-op pipelines where a preceding kernel is launched inside the
# same operator and writes only to a provably disjoint workspace region from
# the stores issued before griddepcontrol_wait().
INTERNAL_DISJOINT_STORE_BEFORE_WAIT_ALLOWLIST = frozenset(
    {
        (
            "flashinfer/experimental/b12x/attention/dsa_indexer/fused_indexer.py",
            "DSAFusedIndexerKernel.kernel",
        ),
        (
            "flashinfer/experimental/b12x/moe/_shared/kernels/dynamic/kernel.py",
            "MoEDynamicKernelBackend.kernel",
        ),
        (
            "flashinfer/experimental/b12x/sequence/mamba_ssd/_chunked.py",
            "_Chunked.grouped_cb",
        ),
    }
)


def _call_attr_name(node: ast.Call) -> str | None:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _is_wait_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    name = _call_attr_name(node)
    if name in WAIT_CALL_NAMES:
        return True
    if name == "inline_asm":
        for arg in node.args:
            if (
                isinstance(arg, ast.Constant)
                and isinstance(arg.value, str)
                and "griddepcontrol.wait" in arg.value
            ):
                return True
    return False


def _is_launch_dep_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    name = _call_attr_name(node)
    if name in LAUNCH_DEP_CALL_NAMES:
        return True
    if name == "inline_asm":
        for arg in node.args:
            if (
                isinstance(arg, ast.Constant)
                and isinstance(arg.value, str)
                and "griddepcontrol.launch_dependents" in arg.value
            ):
                return True
    return False


def _is_literal_false(expr: ast.AST) -> bool:
    return isinstance(expr, ast.Constant) and expr.value is False


def _find_waits_transitive(
    fn: ast.FunctionDef,
    methods: dict[str, ast.FunctionDef],
    seen: set[str] | None = None,
) -> list[int]:
    if seen is None:
        seen = set()
    if fn.name in seen:
        return []
    seen.add(fn.name)
    waits: list[int] = []
    for node in ast.walk(fn):
        if _is_wait_call(node):
            waits.append(node.lineno)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "self"
        ):
            helper = methods.get(node.func.attr)
            if helper is not None:
                waits.extend(_find_waits_transitive(helper, methods, seen))
    return waits


def _is_pdl_guard_expr(test: ast.AST) -> bool:
    lowered = ast.unparse(test).lower()
    return any(
        token in lowered for token in ("pdl", "programmatic", "laguna", "direct_grid")
    )


def _scan_stmts_before_wait(
    stmts: list[ast.stmt],
    param_names: set[str],
    methods: dict[str, ast.FunctionDef] | None = None,
) -> tuple[list[tuple[int, str]], list[tuple[int, str]], bool]:
    """Walk statements in execution order until a PDL wait is reached.

    Returns ``(early_stores, early_launches, reached_wait)``.
    """
    early_stores: list[tuple[int, str]] = []
    early_launches: list[tuple[int, str]] = []
    reached_wait = False

    def _stmt_has_wait(st: ast.AST) -> bool:
        for sub in ast.walk(st):
            if _is_wait_call(sub):
                return True
            if (
                methods is not None
                and isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and isinstance(sub.func.value, ast.Name)
                and sub.func.value.id == "self"
            ):
                helper = methods.get(sub.func.attr)
                if helper is not None and _find_waits_transitive(helper, methods):
                    return True
        return False

    def _record_non_wait_stmt(st: ast.stmt) -> None:
        for sub in ast.walk(st):
            if _is_launch_dep_call(sub):
                early_launches.append((sub.lineno, _call_attr_name(sub) or "launch"))
            elif isinstance(sub, ast.Call):
                cname = _call_attr_name(sub) or ""
                if cname.startswith(GLOBAL_STORE_PREFIXES) or (
                    cname in GLOBAL_STORE_CALL_NAMES
                ):
                    early_stores.append((sub.lineno, cname))
            elif isinstance(sub, ast.Assign):
                for target in sub.targets:
                    if (
                        isinstance(target, ast.Subscript)
                        and isinstance(target.value, ast.Name)
                        and target.value.id in param_names
                    ):
                        early_stores.append(
                            (sub.lineno, f"{target.value.id}[...] = ...")
                        )

    for st in stmts:
        if reached_wait:
            break
        if not _stmt_has_wait(st):
            _record_non_wait_stmt(st)
            continue

        if isinstance(st, ast.Expr):
            reached_wait = True
            break

        if isinstance(st, ast.If):
            # Recurse into the guarded branch so ordering inside e.g.
            # `if const_expr(self.use_pdl): wait(); launch_dependents()` is checked.
            s1, l1, w1 = _scan_stmts_before_wait(st.body, param_names, methods)
            early_stores.extend(s1)
            early_launches.extend(l1)
            if w1 and (_is_pdl_guard_expr(st.test) or not st.orelse):
                reached_wait = True
                break
            if st.orelse:
                s2, l2, w2 = _scan_stmts_before_wait(st.orelse, param_names, methods)
                early_stores.extend(s2)
                if not w1:
                    early_launches.extend(l2)
                if w1 and (w2 or not s2):
                    reached_wait = True
                    break
            continue

        if isinstance(st, (ast.For, ast.While)):
            s1, l1, w1 = _scan_stmts_before_wait(st.body, param_names, methods)
            early_stores.extend(s1)
            early_launches.extend(l1)
            if w1:
                reached_wait = True
                break
            continue

        if isinstance(st, ast.With):
            s1, l1, w1 = _scan_stmts_before_wait(st.body, param_names, methods)
            early_stores.extend(s1)
            early_launches.extend(l1)
            if w1:
                reached_wait = True
                break
            continue

        reached_wait = True
        break

    return early_stores, early_launches, reached_wait


def _resolve_launched_kernel_name(
    launch_call: ast.Call, enclosing_fn: ast.FunctionDef
) -> str | None:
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


def scan_source_for_pdl_wait_violations(
    source: str,
    filename: str = "<string>",
    *,
    allow_store_before_wait: frozenset[tuple[str, str]] = frozenset(),
) -> tuple[int, list[tuple[str, str, str]]]:
    """Scan Python source for PDL wait contract violations.

    Returns ``(checked_kernels, violations)`` where each violation is
    ``(filename, symbol_name, message)``.
    """
    tree = ast.parse(source, filename=filename)
    checked = 0
    violations: list[tuple[str, str, str]] = []

    # 1. CuTe-DSL class kernels launched with `.launch(..., use_pdl=...)`.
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
                use_pdl_kw = next(
                    (kw for kw in sub.keywords if kw.arg == "use_pdl"), None
                )
                if use_pdl_kw is None or _is_literal_false(use_pdl_kw.value):
                    continue
                kname = _resolve_launched_kernel_name(sub, item)
                if kname is None or kname in seen_kernels:
                    continue
                knode = methods.get(kname)
                if knode is None:
                    continue
                seen_kernels.add(kname)
                checked += 1
                symbol = f"{node.name}.{kname}"
                waits = _find_waits_transitive(knode, methods)
                if not waits:
                    violations.append(
                        (
                            filename,
                            symbol,
                            f"{filename}:{sub.lineno}: {symbol} launches with "
                            f"use_pdl={ast.unparse(use_pdl_kw.value)} but emits "
                            "no griddepcontrol.wait",
                        )
                    )
                    continue
                params = {a.arg for a in knode.args.args if a.arg != "self"}
                early_stores, early_launches, _ = _scan_stmts_before_wait(
                    knode.body, params, methods
                )
                if early_launches:
                    ln, lname = early_launches[0]
                    violations.append(
                        (
                            filename,
                            symbol,
                            f"{filename}:{ln}: {symbol} calls {lname}() before "
                            "griddepcontrol.wait while launched with use_pdl",
                        )
                    )
                if early_stores and (filename, symbol) not in allow_store_before_wait:
                    ln, sdesc = early_stores[0]
                    violations.append(
                        (
                            filename,
                            symbol,
                            f"{filename}:{ln}: {symbol} issues global store "
                            f"({sdesc}) before griddepcontrol.wait",
                        )
                    )

    # 2. Triton `@triton.jit` kernels with PDL parameters or `launch_pdl != False`.
    triton_kernels: dict[str, ast.FunctionDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            decs = [ast.unparse(d) for d in node.decorator_list]
            if any("triton.jit" in d or "triton.autotune" in d for d in decs):
                triton_kernels[node.name] = node

    launched_triton_pdl: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            kw = next((k for k in node.keywords if k.arg == "launch_pdl"), None)
            if kw is not None and not _is_literal_false(kw.value):
                callee = ast.unparse(node.func)
                kname = callee.split("[")[0].split(".")[-1]
                if kname in triton_kernels:
                    launched_triton_pdl.add(kname)

    for kname, knode in triton_kernels.items():
        arg_names = {a.arg for a in knode.args.args}
        has_gdc_wait = any(_is_wait_call(sub) for sub in ast.walk(knode))
        if not (kname in launched_triton_pdl or has_gdc_wait):
            continue
        checked += 1
        if not has_gdc_wait:
            violations.append(
                (
                    filename,
                    kname,
                    f"{filename}:{knode.lineno}: Triton kernel {kname} uses "
                    "launch_pdl but emits no tl.extra.cuda.gdc_wait()",
                )
            )
            continue
        early_stores, _, _ = _scan_stmts_before_wait(knode.body, arg_names)
        if early_stores and (filename, kname) not in allow_store_before_wait:
            ln, sdesc = early_stores[0]
            violations.append(
                (
                    filename,
                    kname,
                    f"{filename}:{ln}: Triton kernel {kname} executes global "
                    f"store ({sdesc}) before tl.extra.cuda.gdc_wait()",
                )
            )

    return checked, violations


def test_all_b12x_pdl_kernels_wait_before_global_stores_and_dependent_launches() -> (
    None
):
    total_checked = 0
    violations: list[str] = []
    for path in sorted(EXP.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = str(path.relative_to(REPO))
        checked, errs = scan_source_for_pdl_wait_violations(
            path.read_text(encoding="utf-8"),
            filename=rel,
            allow_store_before_wait=INTERNAL_DISJOINT_STORE_BEFORE_WAIT_ALLOWLIST,
        )
        total_checked += checked
        for _fname, _symbol, msg in errs:
            violations.append(msg)

    assert total_checked >= 30, (
        f"Expected >=30 PDL-launched kernels in b12x, found {total_checked}"
    )
    assert not violations, (
        "PDL griddepcontrol.wait violation(s) in b12x:\n  " + "\n  ".join(violations)
    )


def test_pdl_wait_scanner_catches_regressions_and_allows_valid_patterns() -> None:
    bad_samples = [
        # Missing wait with use_pdl=True (mirrors ReadOnlyFnPartial / M8).
        (
            "class BadNoWait:\n"
            "    def __call__(self, x, out, stream):\n"
            "        self.kernel(x, out).launch(grid=(1, 1, 1), block=(32, 1, 1), use_pdl=True, stream=stream)\n"
            "    @cute.kernel\n"
            "    def kernel(self, x, out):\n"
            "        out[0] = x[0]\n"
            "        cute.arch.griddepcontrol_launch_dependents()\n",
            "emits no griddepcontrol.wait",
        ),
        # launch_dependents before wait (mirrors CombineNormMlpPdl / _ScalarGdnQkConvNormPdl).
        (
            "class BadLaunchBeforeWait:\n"
            "    def __call__(self, x, out, stream):\n"
            "        self.kernel(x, out).launch(grid=(1, 1, 1), block=(32, 1, 1), use_pdl=self.use_pdl, stream=stream)\n"
            "    @cute.kernel\n"
            "    def kernel(self, x, out):\n"
            "        if cutlass.const_expr(self.use_pdl):\n"
            "            cute.arch.griddepcontrol_launch_dependents()\n"
            "        if cutlass.const_expr(self.use_pdl):\n"
            "            cute.arch.griddepcontrol_wait()\n"
            "        out[0] = x[0]\n",
            "before griddepcontrol.wait",
        ),
        # Global store before late wait (mirrors _ScalarGdnVRecurrenceNormPdl).
        (
            "class BadStoreBeforeWait:\n"
            "    def __call__(self, x, out, stream):\n"
            "        self.kernel(x, out).launch(grid=(1, 1, 1), block=(32, 1, 1), use_pdl=self.use_pdl, stream=stream)\n"
            "    @cute.kernel\n"
            "    def kernel(self, x, out):\n"
            "        out[0] = 0\n"
            "        if cutlass.const_expr(self.use_pdl):\n"
            "            cute.arch.griddepcontrol_wait()\n"
            "        out[1] = x[0]\n",
            "issues global store",
        ),
        # st_global_* before wait.
        (
            "class BadStGlobalBeforeWait:\n"
            "    def __call__(self, out_ptr, stream):\n"
            "        self.kernel(out_ptr).launch(grid=(1, 1, 1), block=(32, 1, 1), use_pdl=True, stream=stream)\n"
            "    @cute.kernel\n"
            "    def kernel(self, out_ptr):\n"
            "        st_global_f32(out_ptr, 0.0)\n"
            "        cute.arch.griddepcontrol_wait()\n",
            "issues global store",
        ),
        # Triton tl.store before gdc_wait (mirrors _dynamic_route_plan_kernel).
        (
            "@triton.jit\n"
            "def bad_triton(out_ptr, USE_PDL: tl.constexpr):\n"
            "    tl.store(out_ptr, 0)\n"
            "    if USE_PDL:\n"
            "        tl.extra.cuda.gdc_wait()\n",
            "before tl.extra.cuda.gdc_wait",
        ),
    ]
    for src, expected in bad_samples:
        _, errs = scan_source_for_pdl_wait_violations(src)
        assert errs, f"Expected violation ({expected!r}) for:\n{src}"
        assert any(expected in msg for _, _, msg in errs), (
            f"Expected {expected!r} in {errs}"
        )

    good_samples = [
        # Entry wait before launch_dependents and stores.
        (
            "class GoodWaitThenLaunch:\n"
            "    def __call__(self, x, out, stream):\n"
            "        self.kernel(x, out).launch(grid=(1, 1, 1), block=(32, 1, 1), use_pdl=self.use_pdl, stream=stream)\n"
            "    @cute.kernel\n"
            "    def kernel(self, x, out):\n"
            "        if cutlass.const_expr(self.use_pdl):\n"
            "            cute.arch.griddepcontrol_wait()\n"
            "            cute.arch.griddepcontrol_launch_dependents()\n"
            "        out[0] = x[0]\n"
        ),
        # Static read-only weight prefetch before wait, then dynamic read & store.
        (
            "class GoodWeightPrefetch:\n"
            "    def __call__(self, x, w, out, stream):\n"
            "        self.kernel(x, w, out).launch(grid=(1, 1, 1), block=(32, 1, 1), use_pdl=self.use_pdl, stream=stream)\n"
            "    @cute.kernel\n"
            "    def kernel(self, x, w, out):\n"
            "        w0 = ld_global_nc_v4_u32(w)\n"
            "        if cutlass.const_expr(self.use_pdl):\n"
            "            cute.arch.griddepcontrol_wait()\n"
            "        out[0] = x[0] + w0[0]\n"
        ),
        # Producer-only kernel (use_pdl=False) emitting launch_dependents without wait.
        (
            "class GoodProducerOnly:\n"
            "    def __call__(self, x, out, stream):\n"
            "        self.kernel(x, out).launch(grid=(1, 1, 1), block=(32, 1, 1), use_pdl=False, stream=stream)\n"
            "    @cute.kernel\n"
            "    def kernel(self, x, out):\n"
            "        out[0] = x[0]\n"
            "        cute.arch.griddepcontrol_launch_dependents()\n"
        ),
        # Triton kernel waiting before tl.store.
        (
            "@triton.jit\n"
            "def good_triton(w_ptr, x_ptr, out_ptr, USE_PDL: tl.constexpr):\n"
            "    w = tl.load(w_ptr)\n"
            "    if USE_PDL:\n"
            "        tl.extra.cuda.gdc_wait()\n"
            "    x = tl.load(x_ptr)\n"
            "    tl.store(out_ptr, x * w)\n"
        ),
    ]
    for src in good_samples:
        _, errs = scan_source_for_pdl_wait_violations(src)
        assert not errs, f"Unexpected violation(s) {errs} for:\n{src}"
