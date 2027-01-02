"""Static AST lint: enforce SM co-residency guards on b12x spin-barrier modules.

Kernels executing global-memory spin-wait loops (``spin_wait_global_*`` /
``_spin_wait_global_*``) require every participating CTA to be simultaneously
resident on the active SM partition. Without an active-SM launch guard and
capture-floor recording via ``require_min_compute_sms()``, launching on a
smaller GPU (for example 110-SM Blackwell vs 188-SM export) or a partitioned
CUDA Green Context can deadlock silently.

This stdlib-only AST check enforces across ``flashinfer/experimental/b12x``:
  - Every module that calls ``spin_wait_global_*`` / ``_spin_wait_global_*``
    (directly or transitively via a ``@cute.jit`` helper module) enforces
    ``require_min_compute_sms()`` directly or through an active guard helper.
  - A guard function that calls ``require_min_compute_sms()`` must actually be
    wired to a launcher entrypoint (``run_*``, ``launch*``, ``__call__``) or
    invoked from another module in ``b12x``; dead uncalled stubs do not satisfy
    the contract.
"""

from __future__ import annotations

import ast
from pathlib import Path

from ._ast_helpers import call_attr_name as _call_attr_name

REPO = Path(__file__).resolve().parents[4]
EXP = REPO / "flashinfer/experimental/b12x"

SPIN_WAIT_PREFIXES = ("spin_wait_global_", "_spin_wait_global_")
MIN_SMS_CALL_NAME = "require_min_compute_sms"


def _is_spin_wait_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    name = _call_attr_name(node)
    return bool(name is not None and name.startswith(SPIN_WAIT_PREFIXES))


def _is_cute_kernel_def(node: ast.AST) -> bool:
    if not isinstance(node, ast.FunctionDef):
        return False
    return any("cute.kernel" in ast.unparse(dec) for dec in node.decorator_list)


def _has_kernel_or_launch(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if _is_cute_kernel_def(node):
            return True
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "launch"
        ):
            return True
    return False


def _is_launcher_entry_name(name: str) -> bool:
    return (
        name == "__call__"
        or name == "launch"
        or name.startswith("launch_")
        or name.startswith("_launch_")
        or name.startswith("run_")
    )


def _top_level_and_class_functions(
    tree: ast.Module,
) -> list[tuple[str, ast.FunctionDef]]:
    funcs: list[tuple[str, ast.FunctionDef]] = []
    for item in tree.body:
        if isinstance(item, ast.FunctionDef):
            funcs.append((item.name, item))
        elif isinstance(item, ast.ClassDef):
            for member in item.body:
                if isinstance(member, ast.FunctionDef):
                    funcs.append((member.name, member))
    return funcs


def _called_names_in_node(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            cname = _call_attr_name(sub)
            if cname is not None:
                names.add(cname)
    return names


def _imported_symbols(tree: ast.Module) -> dict[str, str]:
    """Map local bound name -> original imported symbol name."""
    mapping: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                local = alias.asname or alias.name
                mapping[local] = alias.name
    return mapping


def _resolve_called_originals(node: ast.AST, import_map: dict[str, str]) -> set[str]:
    raw = _called_names_in_node(node)
    resolved = set(raw)
    for name in raw:
        orig = import_map.get(name)
        if orig is not None:
            resolved.add(orig)
    return resolved


def scan_sources_for_spin_barrier_min_compute_sms_violations(
    sources: dict[str, str],
) -> tuple[list[str], list[tuple[str, str]]]:
    """Scan Python sources for spin-barrier modules missing ``require_min_compute_sms``.

    Returns ``(checked_modules, violations)`` where ``violations`` is a list of
    ``(filename, message)`` pairs.
    """
    parsed: dict[str, ast.Module] = {
        filename: ast.parse(source, filename=filename)
        for filename, source in sources.items()
    }
    import_maps: dict[str, dict[str, str]] = {
        filename: _imported_symbols(tree) for filename, tree in parsed.items()
    }

    # 1. Collect all functions across all files that directly invoke spin_wait_global_*.
    spin_wait_funcs: dict[str, set[str]] = {}
    helper_spin_exports: set[str] = set()
    kernel_modules: set[str] = set()

    for filename, tree in parsed.items():
        if _has_kernel_or_launch(tree):
            kernel_modules.add(filename)
        direct_fns: set[str] = set()
        for fname, fnode in _top_level_and_class_functions(tree):
            if any(_is_spin_wait_call(sub) for sub in ast.walk(fnode)):
                direct_fns.add(fname)
        # Also catch top-level / module-body calls if any.
        if direct_fns:
            spin_wait_funcs[filename] = direct_fns
            if filename not in kernel_modules:
                helper_spin_exports.update(direct_fns)

    # 2. Propagate spin-wait helper calls across modules (fixed point).
    changed = True
    while changed:
        changed = False
        for filename, tree in parsed.items():
            imap = import_maps[filename]
            file_fns = spin_wait_funcs.setdefault(filename, set())
            for fname, fnode in _top_level_and_class_functions(tree):
                if fname in file_fns:
                    continue
                called = _resolve_called_originals(fnode, imap)
                if called & helper_spin_exports:
                    file_fns.add(fname)
                    changed = True
                    if filename not in kernel_modules:
                        helper_spin_exports.add(fname)

    # 3. Collect all functions that directly or transitively call require_min_compute_sms.
    min_sms_funcs_by_file: dict[str, set[str]] = {}
    min_sms_exported_names: set[str] = {MIN_SMS_CALL_NAME}

    changed = True
    while changed:
        changed = False
        for filename, tree in parsed.items():
            imap = import_maps[filename]
            file_guards = min_sms_funcs_by_file.setdefault(filename, set())
            for fname, fnode in _top_level_and_class_functions(tree):
                if fname in file_guards or fname == MIN_SMS_CALL_NAME:
                    continue
                called = _resolve_called_originals(fnode, imap)
                if called & min_sms_exported_names:
                    file_guards.add(fname)
                    min_sms_exported_names.add(fname)
                    changed = True

    # 4. Collect all function call sites across all files so dead uncalled stubs fail.
    all_calls_by_file: dict[str, set[str]] = {}
    for filename, tree in parsed.items():
        all_calls_by_file[filename] = _resolve_called_originals(
            tree, import_maps[filename]
        )

    def _module_enforces_min_compute_sms(filename: str) -> bool:
        guards = min_sms_funcs_by_file.get(filename, set())
        if not guards:
            return False
        for gname in guards:
            if _is_launcher_entry_name(gname):
                return True
            # Non-entry guard helper must actually be invoked somewhere in the repo.
            if any(gname in calls for calls in all_calls_by_file.values()):
                return True
        return False

    checked_modules: list[str] = []
    violations: list[tuple[str, str]] = []

    for filename in sorted(parsed):
        spin_fns = spin_wait_funcs.get(filename, set())
        if not spin_fns:
            continue
        if filename not in kernel_modules:
            # Pure helper module: ensure at least one kernel module imports/calls it.
            used_by_kernel = any(
                bool(spin_fns & all_calls_by_file[other])
                for other in kernel_modules
                if other != filename
            )
            if not used_by_kernel and not _module_enforces_min_compute_sms(filename):
                violations.append(
                    (
                        filename,
                        f"{filename}: calls spin_wait_global_* in {sorted(spin_fns)} "
                        "without any kernel caller or require_min_compute_sms() guard",
                    )
                )
            continue

        checked_modules.append(filename)
        if not _module_enforces_min_compute_sms(filename):
            violations.append(
                (
                    filename,
                    f"{filename}: calls spin_wait_global_* in {sorted(spin_fns)} "
                    "without enforcing require_min_compute_sms()",
                )
            )

    return checked_modules, violations


def test_all_b12x_spin_wait_global_modules_enforce_require_min_compute_sms() -> None:
    sources: dict[str, str] = {}
    for path in sorted(EXP.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = str(path.relative_to(REPO))
        sources[rel] = path.read_text(encoding="utf-8")

    checked, violations = scan_sources_for_spin_barrier_min_compute_sms_violations(
        sources
    )

    expected_modules = {
        "flashinfer/experimental/b12x/attention/dsa_indexer/fused_indexer.py",
        "flashinfer/experimental/b12x/moe/_shared/kernels/dynamic/kernel.py",
        "flashinfer/experimental/b12x/moe/_shared/kernels/micro/kernel.py",
    }
    missing = expected_modules - set(checked)
    assert not missing, f"Expected spin-barrier modules not scanned: {sorted(missing)}"
    # Prefill128x256 Stream-K uses wait-free atomic last-finisher reduction
    # and must never reintroduce a global spin-wait barrier.
    assert (
        "flashinfer/experimental/b12x/_lib/dense_gemm/_prefill_128x256.py"
        not in set(checked)
    )
    assert not violations, (
        "Spin-barrier require_min_compute_sms() violation(s) in b12x:\n  "
        + "\n  ".join(msg for _, msg in violations)
    )


def test_spin_barrier_min_compute_sms_scanner_catches_regressions_and_allows_valid_patterns() -> (
    None
):
    # 1. Direct spin_wait_global_ge_i32 without require_min_compute_sms fails.
    checked, errs = scan_sources_for_spin_barrier_min_compute_sms_violations(
        {
            "bad_ge.py": (
                "class BadKernel:\n"
                "    @cute.kernel\n"
                "    def kernel(self, addr):\n"
                "        spin_wait_global_ge_i32(addr, 8)\n"
                "    def __call__(self, addr, stream):\n"
                "        self.kernel(addr).launch(grid=(8, 1, 1), block=(128, 1, 1), stream=stream)\n"
            )
        }
    )
    assert checked == ["bad_ge.py"]
    assert errs and "without enforcing require_min_compute_sms()" in errs[0][1]

    # 2. Private _spin_wait_global_eq_i32 without require_min_compute_sms fails.
    checked, errs = scan_sources_for_spin_barrier_min_compute_sms_violations(
        {
            "bad_eq.py": (
                "class BadDyn:\n"
                "    @cute.kernel\n"
                "    def kernel(self, addr):\n"
                "        _spin_wait_global_eq_i32(addr, 0)\n"
            )
        }
    )
    assert checked == ["bad_eq.py"]
    assert errs and "without enforcing require_min_compute_sms()" in errs[0][1]

    # 3. Indirect spin-wait via a @cute.jit helper module propagates to the kernel module.
    checked, errs = scan_sources_for_spin_barrier_min_compute_sms_violations(
        {
            "sync.py": (
                "@cute.jit\n"
                "def _wait_ready(addr, expected):\n"
                "    spin_wait_global_eq_i32(addr, expected)\n"
            ),
            "kernel.py": (
                "from sync import _wait_ready\n"
                "class IndirectBad:\n"
                "    @cute.kernel\n"
                "    def kernel(self, addr):\n"
                "        _wait_ready(addr, 0)\n"
            ),
        }
    )
    assert checked == ["kernel.py"]
    assert errs and errs[0][0] == "kernel.py"

    # 4. Dead uncalled stub calling require_min_compute_sms does not satisfy the contract.
    checked, errs = scan_sources_for_spin_barrier_min_compute_sms_violations(
        {
            "dead_stub.py": (
                "def _never_called(n):\n"
                "    require_min_compute_sms(n)\n"
                "class DeadStubKernel:\n"
                "    @cute.kernel\n"
                "    def kernel(self, addr):\n"
                "        spin_wait_global_eq_i32(addr, 0)\n"
            )
        }
    )
    assert checked == ["dead_stub.py"]
    assert errs and "without enforcing require_min_compute_sms()" in errs[0][1]

    # 5. Pure intrinsic definition module (no calls) is ignored cleanly.
    checked, errs = scan_sources_for_spin_barrier_min_compute_sms_violations(
        {
            "intrinsics.py": (
                "def spin_wait_global_eq_i32(addr, expected):\n"
                "    llvm.inline_asm('spin_loop:')\n"
            )
        }
    )
    assert checked == []
    assert errs == []

    # 6. Direct require_min_compute_sms in launch() passes.
    checked, errs = scan_sources_for_spin_barrier_min_compute_sms_violations(
        {
            "good_direct.py": (
                "class GoodKernel:\n"
                "    @cute.kernel\n"
                "    def kernel(self, addr):\n"
                "        spin_wait_global_eq_i32(addr, 0)\n"
                "    @staticmethod\n"
                "    def launch(fn, grid_x):\n"
                "        require_min_compute_sms(grid_x)\n"
                "        fn(grid_x)\n"
            )
        }
    )
    assert checked == ["good_direct.py"]
    assert errs == []

    # 7. Exported guard helper called from a separate launcher module passes.
    checked, errs = scan_sources_for_spin_barrier_min_compute_sms_violations(
        {
            "sync.py": (
                "@cute.jit\n"
                "def _wait_ready(addr, expected):\n"
                "    spin_wait_global_eq_i32(addr, expected)\n"
            ),
            "good_kernel.py": (
                "from sync import _wait_ready\n"
                "def require_good_min_compute_sms(n):\n"
                "    require_min_compute_sms(n)\n"
                "class GoodKernel:\n"
                "    @cute.kernel\n"
                "    def kernel(self, addr):\n"
                "        _wait_ready(addr, 0)\n"
            ),
            "launcher.py": (
                "from good_kernel import require_good_min_compute_sms\n"
                "def run_good(n):\n"
                "    require_good_min_compute_sms(n)\n"
            ),
        }
    )
    assert checked == ["good_kernel.py"]
    assert errs == []
