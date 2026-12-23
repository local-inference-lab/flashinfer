"""Tests for dynamic L2::cache_hint NVFP4 KV streaming in paged_nvfp4 prefill."""

from __future__ import annotations

import ast
from pathlib import Path
import subprocess

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[4]
_PREFILL_KERNEL_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "attention"
    / "paged_nvfp4"
    / "_prefill_kernel.py"
)
_PREPARATION_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "attention"
    / "paged_nvfp4"
    / "_preparation.py"
)


def _find_function(tree: ast.AST, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Function {name!r} not found")


def test_paged_nvfp4_kv_streaming_ast_and_compile_version():
    tree = ast.parse(_PREFILL_KERNEL_PATH.read_text())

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

    ld_fn = _find_function(tree, "_ld_global_nc_l2_hint_v4_u32")
    ld_calls = [
        n
        for n in ast.walk(ld_fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "inline_asm"
    ]
    assert len(ld_calls) == 1
    assert "ld.global.nc.L2::cache_hint.v4.u32" in str(ld_calls[0].args[2].value)
    side_effects = {
        kw.arg: kw.value for kw in ld_calls[0].keywords if kw.arg == "has_side_effects"
    }
    assert isinstance(side_effects["has_side_effects"], ast.Constant)
    assert side_effects["has_side_effects"].value is True

    prod_fn = _find_function(tree, "_run_e4m3_dequant_producer_half")
    called = {
        n.func.id
        for n in ast.walk(prod_fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert {
        "_selp_l2_policy",
        "create_l2_evict_first_policy",
        "create_l2_evict_normal_policy",
        "_ld_global_nc_l2_hint_v4_u32",
        "ld_global_nc_v4_u32",
        "ld_global_nc_u32",
    } <= called

    prep_tree = ast.parse(_PREPARATION_PATH.read_text())
    versions = [
        n.value.value
        for n in ast.walk(prep_tree)
        if isinstance(n, ast.Assign)
        and len(n.targets) == 1
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id == "_COMPILE_VERSION"
        and isinstance(n.value, ast.Constant)
    ]
    assert versions == [13]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_paged_nvfp4_kv_streaming_gpu_parity_cudagraph_and_sass(monkeypatch, tmp_path):
    from b12x._lib import compiler as b12x_compiler
    from b12x.attention import paged_nvfp4
    from tests.experimental.b12x.attention.test_paged_nvfp4 import (
        _dequant_nvfp4_block16,
        _reference_attention,
    )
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
    paged_nvfp4.clear_caches()
    try:
        torch.manual_seed(731)
        # 1. Single-Q-tile extend (stream_kv=True) + CUDAGraph replay.
        for qo, kv, hq, hkv, D in (
            (4, 512, 32, 4, 128),
            (64, 256, 32, 4, 128),
            (4, 256, 16, 4, 256),
            (4, 256, 64, 4, 128),
        ):
            B, P = 2, 64
            T = B * qo
            npr = (kv + P - 1) // P
            total_pages = B * npr
            q = (
                torch.randn((T, hq, D), dtype=torch.bfloat16, device=device) * 0.2
            ).contiguous()
            k_c = torch.randint(
                0, 256, (total_pages, P, hkv, D // 2), dtype=torch.uint8, device=device
            )
            k_s = torch.randint(
                0x28,
                0x34,
                (total_pages, P, hkv, D // 16),
                dtype=torch.uint8,
                device=device,
            )
            v_c = torch.randint(
                0, 256, (total_pages, P, hkv, D // 2), dtype=torch.uint8, device=device
            )
            v_s = torch.randint(
                0x28,
                0x34,
                (total_pages, P, hkv, D // 16),
                dtype=torch.uint8,
                device=device,
            )
            pt = torch.arange(total_pages, dtype=torch.int32, device=device).view(
                B, npr
            )
            seqlens = torch.full((B,), kv, dtype=torch.int32, device=device)
            cu_q = torch.arange(0, (B + 1) * qo, qo, dtype=torch.int32, device=device)
            out = torch.full_like(q, float("nan"))

            caps = paged_nvfp4.Caps(
                device=device,
                num_q_heads=hq,
                num_kv_heads=hkv,
                head_dim_qk=D,
                head_dim_vo=D,
                page_size=P,
                max_batch=B,
                max_q_per_req=qo,
            )
            pl = paged_nvfp4.plan(caps)
            scratch = [
                torch.empty((s.nbytes,), dtype=torch.uint8, device=device)
                for s in pl.scratch_specs()
            ]
            bind = paged_nvfp4.bind(
                pl,
                scratch=scratch,
                q=q,
                k_cache=k_c,
                k_scales=k_s,
                v_cache=v_c,
                v_scales=v_s,
                output=out,
                page_table=pt,
                cache_seqlens=seqlens,
                cu_seqlens_q=cu_q,
            )
            paged_nvfp4.run(bind)
            torch.cuda.synchronize()

            k_bf16 = _dequant_nvfp4_block16(k_c, k_s)
            v_bf16 = _dequant_nvfp4_block16(v_c, v_s)
            ref = _reference_attention(q, k_bf16, v_bf16, pt, seqlens, cu_q)
            torch.testing.assert_close(out.float(), ref.float(), atol=8e-2, rtol=5e-2)

            if qo == 4 and D == 128:
                out_graph = torch.full_like(q, float("nan"))
                bind_g = paged_nvfp4.bind(
                    pl,
                    scratch=scratch,
                    q=q,
                    k_cache=k_c,
                    k_scales=k_s,
                    v_cache=v_c,
                    v_scales=v_s,
                    output=out_graph,
                    page_table=pt,
                    cache_seqlens=seqlens,
                    cu_seqlens_q=cu_q,
                )
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    paged_nvfp4.run(bind_g)
                graph.replay()
                torch.cuda.synchronize()
                assert torch.equal(out_graph, out)

        # 2. SASS & resource usage audit.
        if cuobjdump is not None:
            found_prefill = 0
            for obj_path in sorted(tmp_path.rglob("*.o")):
                for idx, cubin in enumerate(_extract_em_cuda_cubins(obj_path)):
                    cubin_path = tmp_path / f"{obj_path.stem}_{idx}.cubin"
                    cubin_path.write_bytes(cubin)
                    sass = subprocess.check_output(
                        [cuobjdump, "--dump-sass", str(cubin_path)], text=True
                    )
                    if "PagedNVFP4PrefillKernel" not in sass:
                        continue
                    found_prefill += 1
                    res = subprocess.check_output(
                        [cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True
                    )
                    assert "STACK:0" in res, res
                    assert "LDG.E.128.CONSTANT" in sass
                    assert "desc[" in sass
            assert found_prefill >= 2, (
                f"Expected >=2 paged_nvfp4 prefill cubins, got {found_prefill}"
            )
    finally:
        b12x_compiler.clear_compile_cache()
        paged_nvfp4.clear_caches()
