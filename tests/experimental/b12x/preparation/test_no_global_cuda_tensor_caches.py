"""Forbid global @lru_cache/@cache CUDA-tensor singletons in b12x."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

B12X_ROOT = Path(__file__).resolve().parents[4] / "flashinfer/experimental/b12x"

_CACHE_DECORATORS = frozenset({"lru_cache", "cache"})
_TENSOR_FACTORIES = frozenset(
    {
        "arange",
        "as_tensor",
        "empty",
        "empty_like",
        "eye",
        "from_numpy",
        "full",
        "full_like",
        "linspace",
        "ones",
        "ones_like",
        "rand",
        "randint",
        "randn",
        "scalar_tensor",
        "tensor",
        "zeros",
        "zeros_like",
    }
)


def _is_cache_decorator(decorator: ast.expr) -> bool:
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    if isinstance(target, ast.Name):
        return target.id in _CACHE_DECORATORS
    if isinstance(target, ast.Attribute):
        return target.attr in _CACHE_DECORATORS
    return False


def _is_literal_cpu(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Constant) and expr.value == "cpu":
        return True
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Attribute)
        and expr.func.attr == "device"
        and len(expr.args) == 1
        and isinstance(expr.args[0], ast.Constant)
        and expr.args[0].value == "cpu"
    ):
        return True
    return False


def _find_cached_device_tensor_allocations(tree: ast.AST, label: str) -> list[str]:
    violations: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not any(_is_cache_decorator(dec) for dec in node.decorator_list):
            continue
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Call) or not isinstance(sub.func, ast.Attribute):
                continue
            attr = sub.func.attr
            if attr == "cuda":
                violations.append(f"{label}:{sub.lineno} ({node.name}): .cuda()")
                continue
            if attr in _TENSOR_FACTORIES:
                for kw in sub.keywords:
                    if kw.arg == "device" and not _is_literal_cpu(kw.value):
                        violations.append(
                            f"{label}:{sub.lineno} ({node.name}): {ast.unparse(sub)}"
                        )
            elif attr == "to":
                for kw in sub.keywords:
                    if kw.arg == "device" and not _is_literal_cpu(kw.value):
                        violations.append(
                            f"{label}:{sub.lineno} ({node.name}): {ast.unparse(sub)}"
                        )
                if sub.args and isinstance(sub.args[0], ast.Constant):
                    if isinstance(sub.args[0].value, str) and sub.args[
                        0
                    ].value.startswith("cuda"):
                        violations.append(
                            f"{label}:{sub.lineno} ({node.name}): {ast.unparse(sub)}"
                        )
    return violations


def test_b12x_forbids_global_lru_cache_cuda_tensor_allocators():
    violations: list[str] = []
    checked = 0
    for path in sorted(B12X_ROOT.rglob("*.py")):
        checked += 1
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        violations.extend(
            _find_cached_device_tensor_allocations(
                tree, str(path.relative_to(B12X_ROOT))
            )
        )
    assert checked > 100
    assert violations == [], (
        "Global @lru_cache/@cache CUDA-tensor allocators leak transient pool "
        "addresses across capture and replay:\n" + "\n".join(violations)
    )


def test_detector_rejects_cached_cuda_allocators_and_allows_cpu_tables():
    bad = ast.parse(
        "from functools import lru_cache\n"
        "import torch\n"
        "@lru_cache(maxsize=16)\n"
        "def bad_zero(idx):\n"
        "    return torch.zeros((1,), dtype=torch.int64, device=torch.device('cuda', idx))\n"
        "@lru_cache(maxsize=16)\n"
        "def bad_to(dev):\n"
        "    return torch.arange(4).to(device=dev)\n"
    )
    assert len(_find_cached_device_tensor_allocations(bad, "synthetic.py")) == 2

    good = ast.parse(
        "from functools import lru_cache\n"
        "import torch\n"
        "@lru_cache(maxsize=4)\n"
        "def cpu_lut():\n"
        "    return torch.arange(16, dtype=torch.int32, device='cpu')\n"
    )
    assert _find_cached_device_tensor_allocations(good, "synthetic.py") == []


def test_removed_dsa_and_paged_lru_tensor_singletons_and_active_width():
    from b12x.attention.dsa_indexer import _impl, contiguous_kernel, kernel
    from b12x.attention.paged import _forward

    assert not hasattr(_impl, "_cached_width_cap_tensor")
    assert not hasattr(contiguous_kernel, "_dummy_contiguous_k_tma_desc_ptrs")
    assert not hasattr(kernel, "_dummy_paged_index_k_tma_desc_ptrs")
    assert not hasattr(kernel, "_cached_int32_scalar")
    assert not hasattr(_forward, "_dummy_plane_tma_desc_ptrs")

    seqlens = torch.tensor([128, 1024, 512], dtype=torch.int32)
    first = _impl._make_active_width_tensor(seqlens_per_query=seqlens, width=512)
    second = _impl._make_active_width_tensor(seqlens_per_query=seqlens, width=512)
    assert first.tolist() == [512]
    assert second.tolist() == [512]
    assert first.data_ptr() != second.data_ptr()

    unclamped = _impl._make_active_width_tensor(seqlens_per_query=seqlens, width=2048)
    assert unclamped.tolist() == [1024]


def test_active_width_and_scalar_fill_respect_cuda_mempool_and_graph_capture():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    from b12x.attention.dsa_indexer import _impl

    device = torch.device("cuda")
    seqlens = torch.tensor([64, 4096], dtype=torch.int32, device=device)

    pool_a = torch.cuda.MemPool()
    pool_b = torch.cuda.MemPool()
    with torch.cuda.use_mem_pool(pool_a):
        width_a = _impl._make_active_width_tensor(seqlens_per_query=seqlens, width=2048)
        scalar_a = torch.full((1,), 1, dtype=torch.int32, device=device)
    with torch.cuda.use_mem_pool(pool_b):
        width_b = _impl._make_active_width_tensor(seqlens_per_query=seqlens, width=2048)
        scalar_b = torch.full((1,), 1, dtype=torch.int32, device=device)
    assert width_a.data_ptr() != width_b.data_ptr()
    assert scalar_a.data_ptr() != scalar_b.data_ptr()
    assert int(width_a.item()) == 2048
    assert int(width_b.item()) == 2048

    # Verify fresh device-side fill and active-width clamping capture cleanly.
    stream = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        _impl._make_active_width_tensor(seqlens_per_query=seqlens, width=512)
        torch.full((1,), 1, dtype=torch.int32, device=device)
        torch.zeros((1,), dtype=torch.int64, device=device)
    stream.synchronize()
    with torch.cuda.graph(graph, stream=stream):
        captured_width = _impl._make_active_width_tensor(
            seqlens_per_query=seqlens, width=512
        )
        captured_scalar = torch.full((1,), 1, dtype=torch.int32, device=device)
        captured_dummy = torch.zeros((1,), dtype=torch.int64, device=device)
    graph.replay()
    torch.cuda.synchronize(device)
    assert int(captured_width.item()) == 512
    assert int(captured_scalar.item()) == 1
    assert int(captured_dummy.item()) == 0
