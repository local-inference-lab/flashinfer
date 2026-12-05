"""Static AST lint: forbid bare cutlass.pipeline.Pipeline{Tma,}Async in b12x.

On SM120/SM121, upstream ``cutlass.pipeline.PipelineTmaAsync.consumer_release()``
and ``PipelineAsync.consumer_release()`` omit ``cute.arch.fence_view_async_shared()``,
allowing ``ptxas`` to hoist ``SYNCS.ARRIVE`` ahead of in-flight ``LDSM``/``LDS``
scoreboards.

All b12x kernels must route TMA and async SMEM pipelines through the fenced
wrappers in ``b12x._lib.pipeline``.  This stdlib-only AST check forbids:
  - importing ``PipelineTmaAsync`` or ``PipelineAsync`` from ``cutlass.pipeline``
    (or any ``cutlass.pipeline.*`` submodule) anywhere outside
    ``flashinfer/experimental/b12x/_lib/pipeline.py``, and
  - referencing ``PipelineTmaAsync`` or ``PipelineAsync`` on any module alias
    imported from ``cutlass`` / ``cutlass.pipeline`` (including static
    ``PipelineAsync.consumer_release(...)`` calls).
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
EXP = REPO / "flashinfer/experimental/b12x"
WRAPPER_REL = Path("flashinfer/experimental/b12x/_lib/pipeline.py")

FORBIDDEN_PIPELINE_CLASSES = frozenset({"PipelineTmaAsync", "PipelineAsync"})


def _dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted_name(node.value)
        return f"{prefix}.{node.attr}" if prefix is not None else None
    return None


def scan_source_for_bare_cutlass_pipelines(
    source: str, filename: str = "<string>"
) -> list[str]:
    """Return lint violation strings for bare cutlass.pipeline.Pipeline{Tma,}Async uses."""
    tree = ast.parse(source, filename=filename)
    violations: list[str] = []

    # Track aliases that bind `cutlass` or `cutlass.pipeline` (including submodules).
    # We collect across the module (including function-local imports) conservatively:
    # if a name is ever bound to `cutlass.pipeline` in the file, referencing
    # `<name>.Pipeline{Tma,}Async` is flagged unless that scope rebinds `<name>`
    # to `b12x._lib.pipeline`.
    cutlass_roots: set[str] = set()
    cutlass_pipeline_aliases: set[str] = set()
    direct_forbidden_aliases: dict[str, int] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                if alias.name == "cutlass":
                    cutlass_roots.add(bound)
                elif alias.name == "cutlass.pipeline" or alias.name.startswith(
                    "cutlass.pipeline."
                ):
                    if alias.asname:
                        cutlass_pipeline_aliases.add(alias.asname)
                    else:
                        cutlass_roots.add("cutlass")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "cutlass":
                for alias in node.names:
                    if alias.name == "pipeline":
                        cutlass_pipeline_aliases.add(alias.asname or alias.name)
            elif mod == "cutlass.pipeline" or mod.startswith("cutlass.pipeline."):
                for alias in node.names:
                    if alias.name == "*":
                        violations.append(
                            f"{filename}:{node.lineno}: star import from {mod!r} is forbidden; "
                            "use b12x._lib.pipeline"
                        )
                    elif alias.name in FORBIDDEN_PIPELINE_CLASSES:
                        bound = alias.asname or alias.name
                        direct_forbidden_aliases[bound] = node.lineno
                        violations.append(
                            f"{filename}:{node.lineno}: bare import of {mod}.{alias.name} is "
                            "forbidden; import from b12x._lib.pipeline instead"
                        )

    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        if node.attr not in FORBIDDEN_PIPELINE_CLASSES:
            continue
        dotted = _dotted_name(node.value)
        if dotted is None:
            continue
        parts = dotted.split(".")
        if parts[0] in cutlass_pipeline_aliases and len(parts) == 1:
            violations.append(
                f"{filename}:{node.lineno}: bare {dotted}.{node.attr} is forbidden; "
                "use b12x._lib.pipeline"
            )
        elif len(parts) >= 2 and parts[0] in cutlass_roots and parts[1] == "pipeline":
            violations.append(
                f"{filename}:{node.lineno}: bare {dotted}.{node.attr} is forbidden; "
                "use b12x._lib.pipeline"
            )

    return violations


def test_no_bare_cutlass_tma_or_async_pipelines_in_b12x() -> None:
    violations: list[str] = []
    for path in sorted(EXP.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(REPO)
        if rel == WRAPPER_REL:
            continue
        violations.extend(
            scan_source_for_bare_cutlass_pipelines(path.read_text(), filename=str(rel))
        )
    assert not violations, (
        "Bare cutlass.pipeline.Pipeline{Tma,}Async references are forbidden in "
        "flashinfer/experimental/b12x (missing fence_view_async_shared on SM12x). "
        "Use b12x._lib.pipeline instead:\n  " + "\n  ".join(violations)
    )


def test_unified_pipeline_wrapper_fences_before_arrive() -> None:
    wrapper_path = REPO / WRAPPER_REL
    tree = ast.parse(wrapper_path.read_text(), filename=str(WRAPPER_REL))
    classes = {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name in FORBIDDEN_PIPELINE_CLASSES
    }
    assert set(classes) == FORBIDDEN_PIPELINE_CLASSES

    for cls_name, cls_node in classes.items():
        methods = {n.name: n for n in cls_node.body if isinstance(n, ast.FunctionDef)}
        assert "consumer_release" in methods, (
            f"{cls_name} must override consumer_release()"
        )
        fn = methods["consumer_release"]
        fence_stmt_idx: int | None = None
        arrive_stmt_idx: int | None = None
        for idx, stmt in enumerate(fn.body):
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Call):
                    callee = _dotted_name(sub.func)
                    if callee == "cute.arch.fence_view_async_shared":
                        # Must be top-level unconditional statement (not inside if/if_generate).
                        if (
                            isinstance(stmt, ast.Expr)
                            and stmt.value is sub
                            and fence_stmt_idx is None
                        ):
                            fence_stmt_idx = idx
                    elif callee == "self.sync_object_empty.arrive":
                        if arrive_stmt_idx is None:
                            arrive_stmt_idx = idx
        assert fence_stmt_idx is not None, (
            f"{cls_name}.consumer_release() must unconditionally call "
            "cute.arch.fence_view_async_shared()"
        )
        assert arrive_stmt_idx is not None, (
            f"{cls_name}.consumer_release() must call self.sync_object_empty.arrive(...)"
        )
        assert fence_stmt_idx < arrive_stmt_idx, (
            f"{cls_name}.consumer_release() must emit fence_view_async_shared() "
            "before sync_object_empty.arrive(...)"
        )


def test_scanner_catches_bare_and_allows_fenced_patterns() -> None:
    bad_samples = [
        "import cutlass.pipeline as pipeline\np = pipeline.PipelineTmaAsync.create()\n",
        "import cutlass.pipeline as p\np.PipelineAsync.consumer_release(pipe, st)\n",
        "import cutlass\np = cutlass.pipeline.PipelineTmaAsync.create()\n",
        "from cutlass.pipeline import PipelineTmaAsync\n",
        "from cutlass.pipeline import PipelineAsync as PA\n",
        "from cutlass import pipeline as cp\ncp.PipelineAsync.create()\n",
        "from cutlass.pipeline import *\n",
    ]
    for sample in bad_samples:
        assert scan_source_for_bare_cutlass_pipelines(sample), (
            f"Expected violation for:\n{sample}"
        )

    good_samples = [
        "from b12x._lib import pipeline\np = pipeline.PipelineTmaAsync.create()\n",
        "from b12x._lib import pipeline\npipeline.PipelineAsync.consumer_release(pipe, st)\n",
        "import cutlass.pipeline as pipeline\ns = pipeline.PipelineTmaStore.create()\n",
        "import cutlass\ng = cutlass.pipeline.CooperativeGroup(cutlass.pipeline.Agent.Thread)\n",
    ]
    for sample in good_samples:
        assert not scan_source_for_bare_cutlass_pipelines(sample), (
            f"Unexpected violation for:\n{sample}"
        )
