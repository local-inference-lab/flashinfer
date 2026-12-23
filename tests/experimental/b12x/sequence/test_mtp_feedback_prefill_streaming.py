"""Tests for dynamic TMA L2::cache_hint B-weight streaming in mtp_feedback prefill."""

from __future__ import annotations

import ast
from pathlib import Path
import re
import subprocess

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[4]
_PREFILL_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "sequence"
    / "mtp_feedback"
    / "_cute_prefill.py"
)


def _find_function(tree: ast.AST, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Function {name!r} not found")


def test_mtp_feedback_prefill_streaming_ast_and_compile_spec():
    tree = ast.parse(_PREFILL_PATH.read_text())

    selp_fn = _find_function(tree, "_selp_l2_policy")
    selp_calls = [
        n
        for n in ast.walk(selp_fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "inline_asm"
    ]
    assert len(selp_calls) == 1
    assert "selp.u64" in str(selp_calls[0].args[2].value)

    kernel_cls = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.ClassDef) and n.name == "MTPPrefillBf16GemmKernel"
    )
    kernel_fn = _find_function(kernel_cls, "kernel")
    called = {
        n.func.id
        for n in ast.walk(kernel_fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert {
        "_selp_l2_policy",
        "create_l2_evict_first_policy",
        "create_l2_evict_normal_policy",
    } <= called

    copy_calls = [
        n
        for n in ast.walk(kernel_fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "copy"
    ]
    with_policy = [
        c for c in copy_calls if any(kw.arg == "cache_policy" for kw in c.keywords)
    ]
    without_policy = [
        c for c in copy_calls if not any(kw.arg == "cache_policy" for kw in c.keywords)
    ]
    assert len(with_policy) == 1
    assert len(without_policy) == 1

    spec_versions = [
        n.args[1].value
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "from_key"
        and len(n.args) >= 2
        and isinstance(n.args[0], ast.Constant)
        and n.args[0].value == "sequence.mtp_feedback.prefill_bf16_gemm"
        and isinstance(n.args[1], ast.Constant)
    ]
    assert len(spec_versions) == 1 and spec_versions[0] >= 6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mtp_feedback_prefill_streaming_gpu_parity_cudagraph_and_sass(
    monkeypatch, tmp_path
):
    from b12x._lib import compiler as b12x_compiler
    from b12x.sequence.mtp_feedback import _cute_prefill as mp
    from tests.experimental.b12x.conftest import require_b12x
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    require_b12x()
    cuobjdump = _find_cuobjdump()
    device = torch.device("cuda:0")

    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(tmp_path))
    b12x_compiler.clear_compile_cache()
    mp._KERNEL_CACHE.clear()
    try:
        torch.manual_seed(733)
        N, K = 512, 512
        # Single-M-tile (live_rows <= tile_m=64), multi-M-tile (live_rows=128 > 64),
        # and fused add_token_path epilogue + CUDAGraph replay.
        for rows, live, add_tp in ((64, 48, False), (128, 128, False), (64, 64, True)):
            x = (
                torch.randn((rows, K), dtype=torch.bfloat16, device=device) * 0.25
            ).contiguous()
            w = (
                torch.randn((N, K), dtype=torch.bfloat16, device=device) * 0.25
            ).contiguous()
            tp = (
                (
                    torch.randn((rows, N), dtype=torch.bfloat16, device=device) * 0.25
                ).contiguous()
                if add_tp
                else None
            )
            out = torch.full(
                (rows, N), float("nan"), dtype=torch.bfloat16, device=device
            )
            fn = mp.compile_mtp_prefill_bf16_gemm(
                rows,
                N,
                K,
                device=device,
                streams=1,
                add_token_path=add_tp,
            )
            fn(x, w, out, token_path=tp, live_rows=live)
            torch.cuda.synchronize()
            ref = torch.matmul(x[:live].float(), w.float().t()).to(torch.bfloat16)
            if add_tp:
                ref = (ref.float() + tp[:live].float()).to(torch.bfloat16)
            torch.testing.assert_close(out[:live], ref, atol=2e-2, rtol=2e-2)

            if rows == 64 and not add_tp:
                out_g = torch.full_like(out, float("nan"))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    fn(x, w, out_g, live_rows=live)
                graph.replay()
                torch.cuda.synchronize()
                assert torch.equal(out_g[:live], out[:live])

        if cuobjdump is not None:
            checked = 0
            k_tiles = K // 64
            for obj_path in sorted(tmp_path.rglob("*.o")):
                for idx, cubin in enumerate(_extract_em_cuda_cubins(obj_path)):
                    cubin_path = tmp_path / f"{obj_path.stem}_{idx}.cubin"
                    cubin_path.write_bytes(cubin)
                    sass = subprocess.check_output(
                        [cuobjdump, "--dump-sass", str(cubin_path)], text=True
                    )
                    res = subprocess.check_output(
                        [cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True
                    )
                    assert "STACK:0" in res, res
                    utma = [l for l in sass.splitlines() if "UTMALDG" in l]
                    n_urz = sum("desc[URZ]" in l for l in utma)
                    n_dyn = sum(bool(re.search(r"desc\[UR\d+\]", l)) for l in utma)
                    # A loads stay default-cached (URZ); B loads carry dynamic L2::cache_hint (UR<n>).
                    assert n_urz == k_tiles and n_dyn == k_tiles, (
                        n_urz,
                        n_dyn,
                        k_tiles,
                    )
                    checked += 1
            assert checked >= 2
    finally:
        b12x_compiler.clear_compile_cache()
        mp._KERNEL_CACHE.clear()
